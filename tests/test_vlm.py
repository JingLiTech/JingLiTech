"""Offline CPU contract tests. Tiny shapes exercise the actual Qwen3 and SigLIP classes."""
import itertools
import json
import math
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

from dataset.vlm_dataset import (DynamicTileBatchSampler, VLMDPODataset, VLMDataset, vlm_collate_fn,
                                 vlm_dpo_collate_fn)
from dataset.encoding import prepare_turns
from model.model_lora import apply_lora, mark_only_lora_trainable, merge_adapter_weights, save_lora
from model.model_vlm import JllamaVisionConfig, JllamaVisionForConditionalGeneration, DynamicAnyResProcessor
from model.weights import load_tokenizer, config_for, QWEN_DIR, read_weights
from scripts.eval_vlm_benchmarks import score
from scripts.build_vlm_datasets import main as build_data
from scripts.build_benchmark_holdout import scan_local_benchmark_dir
from scripts.make_demo_data import make_demo
from trainer.train import prepare_model, train, options
from trainer.train_vlm_dpo import compute_vlm_dpo_loss, dpo_step


def tiny():
    c = JllamaVisionConfig(hidden_size=32, num_hidden_layers=2, intermediate_size=48,
                           num_attention_heads=4, head_dim=8, num_key_value_heads=2,
                           vocab_size=128, vision_hidden_size=16, vision_num_heads=2,
                           vision_intermediate_size=32, vision_image_size=16, vision_patch_size=4,
                           vision_num_layers=8, vision_mid_layer=2, projector_intermediate_size=32,
                           bos_token_id=1, eos_token_id=2, pad_token_id=0,
                           image_token_id=12, vision_bos_token_id=9, vision_eos_token_id=10)
    return JllamaVisionForConditionalGeneration(c)


def fixture():
    ids = torch.tensor([[1, 9, 12, 12, 12, 12, 10, 37, 46, 29, 2], [1, 21, 26, 2, 0, 0, 0, 0, 0, 0, 0]])
    labels = torch.full_like(ids, -100)
    labels[0, -3:] = ids[0, -3:]
    labels[1, 2:4] = ids[1, 2:4]
    return dict(input_ids=ids, labels=labels, pixel_values=torch.randn(1, 3, 16, 16),
                tile_slots=torch.tensor([0]), sources=["ocr", "text"], non_pad_tokens=15)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_production_counts(self):
        with torch.device("meta"):
            m = JllamaVisionForConditionalGeneration()
            counts = [28475392, 624525312, 700104704, 928214016, 624525312]
            for stage, count in zip(("1", "2a", "2b", "2c", "3"), counts):
                m.configure_stage(stage)
                self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), count)
            self.assertIs(m.llm.lm_head.weight, m.get_input_embeddings().weight)

    def test_selected_logits_and_gradients(self):
        m = tiny().eval()
        b = fixture()
        out = m(**b, chunk_size=2)
        logits = m(b["input_ids"], pixel_values=b["pixel_values"]).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 128), b["labels"][:, 1:].reshape(-1))
        torch.testing.assert_close(out.loss, loss)
        self.assertEqual(out.valid_tokens.item(), 5)
        self.assertIsNone(out.logits)
        for weight in [m.llm.lm_head.weight, m.vision_proj.down_proj.weight]:
            actual, expected = [torch.autograd.grad(l, weight, retain_graph=True)[0] for l in (out.loss, loss)]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)

    def test_freeze_and_checkpoint(self):
        m = tiny()
        for stage in ("1", "2a", "2b", "2c"):
            m.configure_stage(stage)
            m.zero_grad(set_to_none=True)
            m(**fixture(), chunk_size=2).loss.backward()
            self.assertTrue(m.vision_proj.down_proj.weight.grad.norm() > 0)
            self.assertEqual(m.llm.lm_head.weight.grad is None, stage == "1")
            v = m.vision_tower.backbone.vision_model
            self.assertEqual(v.embeddings.patch_embedding.weight.grad is not None, stage == "2c")
            self.assertEqual(v.encoder.layers[-1].mlp.fc1.weight.grad is not None, stage in ("2b", "2c"))

    def test_calibration_inside_amp(self):
        m = tiny().configure_stage("1")
        b = fixture()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            feat = m.extract_vision_features(b["pixel_values"])
            stats = m.vision_proj.calibrate_to_text_l2_norm(m.llm.lm_head.weight, *feat)
            result = m(**b)
        result.loss.backward()
        self.assertIsNotNone(m.vision_proj.down_proj.weight.grad)
        self.assertGreater(stats["applied_scale"], 0)

    def test_dpo_shared_features(self):
        m, ref = prepare_model(tiny(), "3", "cpu")
        self.assertIs(m.vision_tower, ref.vision_tower)
        self.assertIsNot(m.llm, ref.llm)
        calls = []
        m.vision_tower.register_forward_hook(lambda *args: calls.append(1))
        b = fixture()
        ids = b["input_ids"]
        other = ids.clone()
        other[0, -2] = 55
        mask = b["labels"].ne(-100)
        batch = dict(chosen_input_ids=ids, rejected_input_ids=other, chosen_loss_mask=mask,
                     rejected_loss_mask=mask, shared_pixel_values=b["pixel_values"],
                     shared_tile_slots=b["tile_slots"], valid=torch.ones(2))
        args = SimpleNamespace(beta=0.15, chunk_size=2, nll_loss_coef=0.05, length_norm=False)
        loss, metrics = dpo_step(m, ref, batch, args)
        loss.backward()
        self.assertAlmostEqual(metrics["dpo_loss"], math.log(2), places=5)
        self.assertEqual(calls, [1])
        self.assertTrue(m.llm.lm_head.weight.grad.norm() > 0)
        self.assertTrue(all(p.grad is None for p in ref.parameters()))

    def test_dpo_normalization(self):
        pol = -torch.arange(1, 13).view(4, 3).float()
        mask = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 0, 0], [1, 1, 0]])
        for norm in (True, False):
            total, metrics = compute_vlm_dpo_loss(pol, pol*0, mask, torch.ones(2), length_norm=norm)
            self.assertAlmostEqual(metrics["nll_loss"], 2.5)
            parts = []
            for indices in ([0, 2], [1, 3]):
                parts.append(compute_vlm_dpo_loss(pol[indices], pol[indices]*0, mask[indices],
                             torch.ones(1), length_norm=norm, window_counts=(2, 4))[0])
            torch.testing.assert_close(total, sum(parts))

    def test_generation_and_roundtrip(self):
        m = tiny().eval()
        b = fixture()
        calls = []
        handle = m.vision_tower.register_forward_hook(lambda *args: calls.append(1))
        ids = b["input_ids"][:1]
        generated = m.generate(ids, b["pixel_values"], max_new_tokens=3)
        self.assertEqual(calls, [1])
        self.assertTrue(torch.equal(generated[:, :ids.size(1)], ids))
        handle.remove()
        with tempfile.TemporaryDirectory() as d:
            JllamaVisionConfig.register_for_auto_class()
            JllamaVisionForConditionalGeneration.register_for_auto_class("AutoModel")
            m.save_pretrained(d)
            loaded = AutoModel.from_pretrained(d, trust_remote_code=True, local_files_only=True)
            torch.testing.assert_close(loaded(**b).loss, m(**b).loss)
            self.assertIs(loaded.llm.lm_head.weight, loaded.get_input_embeddings().weight)

    def test_missing_inputs(self):
        with self.assertRaises(FileNotFoundError):
            read_weights("not-a-real-checkpoint.pth")
        with self.assertRaises(ValueError):
            tiny()(torch.tensor([[1,12,2]]))
        with self.assertRaises(ValueError):
            tiny()(torch.tensor([[1,2]]), pixel_values=torch.zeros(1,3,16,16))

    def test_lora_merge(self):
        base = tiny().eval()
        adapted = copy.deepcopy(base)
        count = apply_lora(adapted, rank=2, lora_alpha=4.)
        self.assertGreater(count, 0)
        mark_only_lora_trainable(adapted)
        batch = fixture()
        adapted(**batch).loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in adapted.parameters()))
        with torch.no_grad():
            for module in adapted.modules():
                if hasattr(module, "lora"):
                    module.lora.B.weight.normal_(std=0.02)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "lora.pth"
            save_lora(adapted, path)
            merge_adapter_weights(base, path)
            torch.testing.assert_close(base(**batch).token_logps, adapted(**batch).token_logps,
                                       atol=5e-4, rtol=1e-4)

    def test_tile_budgets(self):
        proc = DynamicAnyResProcessor()
        self.assertEqual(proc.select_single_grid(640,480), (1,1))
        self.assertEqual(proc.select_single_grid(1500,800), (1,2))
        self.assertEqual(proc.plan_sample_grids([(800,800)]*2, 12), [(1,1), (2,2)])
        with self.assertRaises(ValueError):
            proc.plan_sample_grids([(800,800)]*7, 12)
        sampler = DynamicTileBatchSampler([512]*5, [6]*5, 4, max_tiles_per_microbatch=12)
        self.assertTrue(all(len(batch) <= 2 for batch in sampler))
        self.assertEqual(sorted(itertools.chain.from_iterable(sampler)), list(range(5)))

    def test_sft_dpo_train_loops(self):
        with tempfile.TemporaryDirectory() as root:
            for stage in ("2a", "2b", "2c", "3"):
                m, ref = prepare_model(tiny(), stage, "cpu")
                args = options(stage, ["--device", "cpu", "--save_dir", root, "--checkpoint_dir", root,
                                       "--accumulation_steps", "2", "--num_workers", "0"])
                b = fixture()
                if ref is not None:
                    mask = b["labels"].ne(-100)
                    b = dict(chosen_input_ids=b["input_ids"], rejected_input_ids=b["input_ids"].clone(),
                             chosen_loss_mask=mask, rejected_loss_mask=mask, shared_pixel_values=b["pixel_values"],
                             shared_tile_slots=b["tile_slots"], valid=torch.ones(2),
                             chosen_len=mask.sum(1), rejected_len=mask.sum(1), is_multimodal=torch.tensor([1, 0]))
                    b["rejected_input_ids"][0,-2] = 34
                sampler = DynamicTileBatchSampler([1]*3, [1]*3, 1)
                loader = DataLoader([b]*3, batch_sampler=sampler, collate_fn=lambda x: x[0])
                self.assertTrue(train(m, ref, loader, {"mm": loader}, args, {}, lambda: False))
                self.assertTrue((Path(root)/f"{args.save_weight}_32.pth").is_file())

    def test_resume_matches_continuous_training(self):
        with tempfile.TemporaryDirectory() as root:
            samples = [{k: v[:1] if isinstance(v, torch.Tensor) else v for k, v in fixture().items()}
                       for _ in range(5)]
            sampler = DynamicTileBatchSampler([1]*5, [1]*5, 1)
            loader = DataLoader(samples, batch_sampler=sampler, collate_fn=lambda x: x[0])
            args = options("1", ["--device", "cpu", "--save_dir", root, "--checkpoint_dir", root,
                                 "--accumulation_steps", "2", "--calibrate_norm", "0", "--epochs", "2"])
            def new_model():
                torch.manual_seed(42)
                return tiny().configure_stage("1")

            full = new_model()
            self.assertTrue(train(full, None, loader, {}, args, {}, lambda: False))
            args.save_weight = "resumed"
            args.max_steps = 2
            self.assertFalse(train(new_model(), None, loader, {}, args, {}, lambda: False))
            with self.assertRaisesRegex(ValueError, "settings or data changed"):
                train(new_model(), None, loader, {}, args, {"changed": True}, lambda: False)
            args.max_steps = 0
            resumed = new_model()
            self.assertTrue(train(resumed, None, loader, {}, args, {}, lambda: False))
            torch.testing.assert_close(full.state_dict(), resumed.state_dict(), atol=0, rtol=0)

    def test_metrics(self):
        self.assertEqual(score("42", "40", "relaxed"), 1)
        self.assertEqual(score("[0,0,100,100]", "[0,0,100,50]", "box"), 1)
        self.assertAlmostEqual(score("abcd", "abce", "anls"), 0.75)


@unittest.skipUnless((QWEN_DIR / "tokenizer.json").is_file(), "Requires the official Qwen3 tokenizer")
class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = load_tokenizer()

    def test_native_roles(self):
        self.assertEqual(config_for(self.t).image_token_id, 151655)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_demo(root)
            rows = VLMDataset(root / "stage1.jsonl", self.t, root, max_length=640, force_single_tile=True)
            row = rows[0]
            self.assertEqual(row["input_ids"].count(151655), 144)
            target = self.t.decode([id_ for id_ in row["labels"] if id_ >= 0])
            self.assertIn("red", target)
            self.assertNotIn("What", target)
            self.assertNotIn("<|image_pad|>", target)
            self.assertEqual(vlm_collate_fn([row], self.t.pad_token_id)["num_tiles"], 1)
            dp = VLMDPODataset(root / "dpo.jsonl", self.t, root)
            self.assertEqual(vlm_dpo_collate_fn([dp[0]])["shared_pixel_values"].size(0), 1)

    def test_unmatched_and_overlong(self):
        prompt = [{"role":"user","content":"<image> hi"}]
        branches = [prompt+[dict(role="assistant",content="hi")],
                    [dict(role="user",content="bye"),dict(role="assistant",content="bye")]]
        with self.assertRaises(ValueError):
            prepare_turns(self.t, DynamicAnyResProcessor(), branches, [(16,16)], 2048)
        with self.assertRaises(ValueError):
            prepare_turns(self.t, DynamicAnyResProcessor(), branches[:1], [(16,16)], 50)

    def test_build_shared_splits_and_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw, out, bench = root / "raw", root / "data", root / "bench"
            make_demo(raw)
            bench.mkdir()
            question = "Which colour is the square in the picture?"
            (bench / "qa.jsonl").write_text(json.dumps(dict(question=question, image="../raw/0.png")))
            images, text = scan_local_benchmark_dir(str(bench))
            index = bench / "holdout_index.json"
            index.write_text(json.dumps(dict(images=images, text_13grams=sorted(text))))
            prompt = dict(role="user", content=question)
            pair = dict(chosen=[prompt, dict(role="assistant", content="yes")],
                        rejected=[prompt, dict(role="assistant", content="no")])
            with (raw / "dpo.jsonl").open("a") as f:
                f.write(json.dumps(pair) + "\n")
            build_data(["--raw_vlm_dir", str(raw), "--out_dir", str(out), "--holdout_index", str(index),
                        "--val_ratio", "0.25", "--min_free_gib", "0"])
            report = json.loads((out / "val/build_report.json").read_text())
            self.assertEqual(report["text_holdout_blocked"], 1)
            self.assertGreater(report["deduplication"]["holdout_blocked"], 0)

            def ids(stem):
                rows = (out / (stem + ".jsonl")).read_text().splitlines()
                return {r["id"] for r in map(json.loads, rows) if r["images"]}

            train_ids, val_ids = ids("vlm_pretrain_train"), ids("val/vlm_pretrain_val")
            self.assertFalse(train_ids & val_ids)
            self.assertEqual(train_ids | val_ids, set(map(str, range(1, 8))))
            self.assertEqual(train_ids, ids("vlm_sft_2a_train"))
            self.assertEqual(train_ids, ids("vlm_dpo_train"))
            self.assertEqual(val_ids, ids("val/vlm_dpo_val"))
