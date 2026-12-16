"""Regression tests for stage handoff, assistant masking and batched generation."""
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from dataset.encoding import chat_ids
from dataset.vlm_dataset import assistant_markers, category, find_assistant_label_mask, VLMDPODataset
from model.weights import initialize, load_tokenizer, QWEN_DIR, read_weights
from scripts.build_vlm_datasets import main as build
from scripts.make_demo_data import make_demo
from scripts.prepare_stage2b import LUSITANO, SYNTH, main as prepare_stage2b
from tests.test_vlm import tiny
from trainer.stage_weights import record_selection, select_weights, signature
from trainer.train import make_loader, metadata, options, prepare_model
from trainer.train_vlm_dpo import compute_vlm_dpo_loss
from trainer.trainer_utils import save_weights


class StageTests(unittest.TestCase):
    def test_48_gib_batch_defaults_and_overrides(self):
        device = SimpleNamespace(name="NVIDIA GeForce RTX 4090", total_memory=48 * (1 << 30))
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.get_device_properties", return_value=device):
            for stage, effective in (("1", 128), ("2a", 96), ("2b", 96), ("2c", 96), ("3", 32)):
                with self.subTest(stage=stage):
                    args = options(stage, ["--device", "cuda:0"])
                    self.assertEqual(args.batch_size * args.accumulation_steps, effective)
                    self.assertEqual(args.max_tiles_per_microbatch, args.batch_size * (1 if stage == "1" else 5))
            args = options("2b", ["--device", "cuda:0", "--batch_size", "3", "--accumulation_steps", "7"])
            self.assertEqual((args.batch_size, args.accumulation_steps), (3, 7))
            device.total_memory = 24 * (1 << 30)
            args = options("2b", ["--device", "cuda:0"])
            self.assertEqual((args.batch_size, args.accumulation_steps, args.max_tiles_per_microbatch), (1, 96, 12))

    def test_learning_rate_precedence(self):
        args = options("2b", ["--learning_rate", "3e-6"])
        self.assertEqual((args.lr_llm, args.lr_proj, args.lr_vit), (3e-6,)*3)
        args = options("2c", ["--lr_vit", "1e-7", "--learning_rate", "3e-6", "--lr_llm", "2e-6"])
        self.assertEqual((args.lr_llm, args.lr_proj, args.lr_vit), (2e-6, 3e-6, 1e-7))
        self.assertEqual(options("2b", []).lr_vit, 2e-6)

    def test_stage_precision(self):
        with tempfile.TemporaryDirectory() as d:
            m = tiny().configure_stage("2b")
            path = Path(d) / "stage.pth"
            save_weights(m, path)
            sd = read_weights(path)
            self.assertEqual(sd["vision_proj.down_proj.weight"].dtype, torch.float32)
            self.assertEqual(sd["llm.lm_head.weight"].data_ptr(), sd["llm.model.embed_tokens.weight"].data_ptr())
            loaded = initialize(m.config, checkpoint=path)
            torch.testing.assert_close(m.state_dict(), loaded.state_dict(), rtol=0, atol=0)

    def test_stale_best_and_incomplete_stage(self):
        with tempfile.TemporaryDirectory() as d:
            last, best = (Path(d) / name for name in ("test_1024.pth", "test_best_1024.pth"))
            best.write_bytes(b"old")
            last.write_bytes(b"new")
            with self.assertWarns(UserWarning):
                self.assertEqual(select_weights(d, "test"), last)
            record_selection(last)
            with self.assertRaises(ValueError):
                select_weights(d, "test")
            best.write_bytes(b"current")
            record_selection(last, signature(best), completed=True)
            self.assertEqual(select_weights(d, "test"), best)
            best.write_bytes(b"unrelated")
            with self.assertWarns(UserWarning):
                self.assertEqual(select_weights(d, "test"), last)

    def test_metadata_tracks_content_not_output_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("train.jsonl", "tokenizer.json", "tokenizer_config.json", "prev.pth"):
                (root / name).write_bytes(b"data")
            args = options("3", ["--data_path", str(root/"train.jsonl"), "--dataset_dir", d,
                                 "--tokenizer_dir", d, "--from_weight", str(root/"prev.pth")])
            cfg = tiny().config
            before = metadata(args, cfg)
            args.save_dir, args.checkpoint_dir = root/"out", root/"checkpoint"
            args.from_weight = args.from_weight.rename(root/"moved.pth")
            self.assertEqual(metadata(args, cfg), before)
            args.from_weight.write_bytes(b"diff")
            self.assertNotEqual(metadata(args, cfg), before)

    def test_batch_padding(self):
        torch.manual_seed(42)
        m = tiny().eval()
        for vision in (False, True):
            prefix = [1, 9, 12, 12, 12, 12, 10] if vision else [1]
            pixels = torch.randn(2, 3, 16, 16) if vision else None
            rows = [prefix+[43], prefix+[56, 90, 77]]
            opts = dict(max_new_tokens=3, min_new_tokens=3)
            expected = torch.cat([m.generate(torch.tensor([row]), pixels[i:i+1] if vision else None,
                                             **opts)[:, -3:] for i, row in enumerate(rows)])
            for row in (rows[0]+[0, 0], [0, 0]+rows[0]):
                ids = torch.tensor([row, rows[1]])
                result = m.generate(ids, pixels, **opts)
                self.assertTrue(torch.equal(result[:, :-3], ids))
                self.assertTrue(torch.equal(result[:, -3:], expected))
        with self.assertRaises(ValueError):
            m.generate(torch.zeros(1, 4, dtype=torch.long), **opts)

    def test_dpo_fast_path(self):
        policy = torch.randn(4, 4, requires_grad=True)
        ref = torch.randn_like(policy)
        for valid in (torch.tensor([1., 0.]), torch.zeros(2)):
            args = (policy, ref, torch.ones_like(policy), valid)
            full, _ = compute_vlm_dpo_loss(*args)
            fast, metrics = compute_vlm_dpo_loss(*args, return_metrics=False)
            self.assertFalse(metrics)
            torch.testing.assert_close(full, fast)
            torch.testing.assert_close(torch.autograd.grad(full, policy), torch.autograd.grad(fast, policy))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA AMP")
    def test_reference_embedding_precision(self):
        m, ref = prepare_model(tiny(), "3", "cuda")
        self.assertIs(ref.get_input_embeddings().weight, ref.llm.lm_head.weight)
        torch.testing.assert_close(m.get_input_embeddings().weight, ref.get_input_embeddings().weight,
                                   atol=0, rtol=0)


@unittest.skipUnless((QWEN_DIR / "tokenizer.json").is_file(), "Requires Qwen3 tokenizer")
class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()

    def test_model_identity_supplements_default_sft_and_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = tiny().config
            previous = root / "previous.pth"
            previous.write_bytes(b"checkpoint")
            args = options("2a", ["--dataset_dir", d, "--from_weight", str(previous), "--num_workers", "0"])
            sample = dict(source="base", images=[], conversations=[
                dict(role="user", content="What is OCR?"),
                dict(role="assistant", content="OCR recognizes text in images."),
            ])
            args.data_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            before = metadata(args, config)
            identity = root / "model_identity_sft.jsonl"
            identity.write_text(json.dumps(dict(sample, source="model_identity_sft")) + "\n", encoding="utf-8")

            train = make_loader(args.data_path, self.tok, config, args, True).dataset
            self.assertEqual([train[0]["source"], train[-1]["source"]], ["base", "model_identity_sft"])
            validation = make_loader(args.data_path, self.tok, config, args, False).dataset
            self.assertEqual(len(validation), 1)
            self.assertNotIn("identity_train_file", before)
            self.assertEqual(metadata(args, config)["identity_train_file"][0], str(identity))

    def test_stage2b_specialized_conversion_and_loading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            synth, fabric = root / "synth_jdoc", root / "lusitano_v2"
            synth.mkdir()
            fabric.mkdir()

            def image_bytes(shade, format):
                buffer = io.BytesIO()
                Image.new("RGB", (100, 80), (shade, 0, 0)).save(buffer, format=format)
                return buffer.getvalue()

            def archive(part, files):
                path = fabric / f"LUSITANOv2_{part}.tar.zst"
                with pa.output_stream(str(path), compression="zstd") as stream:
                    with tarfile.open(fileobj=stream, mode="w|") as tar:
                        for name, data in files.items():
                            member = tarfile.TarInfo(name)
                            member.size = len(data)
                            tar.addfile(member, io.BytesIO(data))
                return path

            parquet = synth / "train.parquet"
            pq.write_table(pa.Table.from_pylist([
                dict(id=str(i), text="ナイロン,80%", image={"bytes": image_bytes(i * 30, "PNG")})
                for i in range(3)
            ]), parquet)
            labels = archive("labels", {"labels/train/with_defect.txt": b"0 0.2 0.2 0.2 0.2\n",
                                        "labels/train/outside.txt": b"0 0.2 0.2 0.2 0.2\n1 0.6 0.6 0.2 0.2\n",
                                        "labels/val/annotated.txt": b"0 0.6 0.6 0.2 0.2\n",
                                        "labels/val/outside.txt": b"2 0.6 0.6 0.2 0.2\n"})
            train_images = archive("images_train", {"images/train/with_defect.tif": image_bytes(12, "TIFF"),
                                                    "images/train/normal.tif": image_bytes(13, "TIFF"),
                                                    "images/train/outside.tif": image_bytes(15, "TIFF")})
            val_images = archive("images_val", {"images/val/annotated.tif": image_bytes(14, "TIFF"),
                                                "images/val/outside.tif": image_bytes(16, "TIFF")})
            pinned = root / "manifest.tsv"
            pinned.write_text("".join(f"{path.relative_to(root)}\t{path.stat().st_size}\t-\tunused\n"
                                      for path in (parquet, labels, train_images, val_images)))
            params = ["--cache-dir", d, "--dataset-dir", d, "--build-only"]
            with patch("scripts.prepare_stage2b.MANIFEST", pinned):
                prepare_stage2b(params)
            output = root / "stage2b_specialized"
            manifest = output / "train.jsonl"
            previous_mtime = manifest.stat().st_mtime_ns
            with patch("scripts.prepare_stage2b.MANIFEST", pinned):
                prepare_stage2b(params)
            self.assertEqual(previous_mtime, manifest.stat().st_mtime_ns)
            train = [json.loads(line) for line in manifest.read_text().splitlines()]
            val = [json.loads(line) for line in (output / "val.jsonl").read_text().splitlines()]
            self.assertEqual((len(train), len(val)), (4, 2))
            stats = json.loads((output / "report.json").read_text())["sources"][LUSITANO]
            self.assertEqual((stats["train_excluded_label_images"], stats["val_excluded_label_images"]), (1, 1))
            self.assertTrue({row["images"][0] for row in train}.isdisjoint(row["images"][0] for row in val))
            self.assertIn("ナイロン,80%", {row["conversations"][-1]["content"] for row in train})
            self.assertIn("瑕疵 <|box_start|>[100,100,300,300]<|box_end|>",
                          {row["conversations"][-1]["content"] for row in train})
            self.assertIn("未见瑕疵。", {row["conversations"][-1]["content"] for row in train})

            pack = root / "LUSITANOv2_stage2b.tar"
            with patch("scripts.prepare_stage2b.MANIFEST", pinned):
                prepare_stage2b(["--cache-dir", d, "--pack-lusitano", str(pack)])
                packed_output = root / "packed_output"
                prepare_stage2b(["--cache-dir", d, "--dataset-dir", str(packed_output), "--wait-for-lusitano-pack"])
            result = packed_output / "stage2b_specialized"
            for split in ("train", "val"):
                self.assertEqual((result / f"{split}.jsonl").read_bytes(), (output / f"{split}.jsonl").read_bytes())

            previous = root / "previous.pth"
            previous.write_bytes(b"checkpoint")
            config = tiny().config
            for stage in ("2a", "2b", "2c"):
                args = options(stage, ["--dataset_dir", d, "--from_weight", str(previous), "--num_workers", "0"])
                baseline = dict(source="base", images=[], conversations=[
                    dict(role="user", content="Test"), dict(role="assistant", content="OK")])
                args.data_path.write_text(json.dumps(baseline) + "\n", encoding="utf-8")
                identity = root / "model_identity_sft.jsonl"
                identity.write_text(json.dumps(dict(baseline, source="model_identity_sft")) + "\n", encoding="utf-8")
                data = make_loader(args.data_path, self.tok, config, args, True).dataset
                self.assertEqual(len(data), 2 if stage == "2a" else 6)
                self.assertEqual(data[1]["source"], "model_identity_sft")
                if stage != "2a":
                    self.assertEqual((data[2]["source"], data[-1]["source"]), (SYNTH, LUSITANO))
                    self.assertEqual(metadata(args, config)["specialized_train_file"][0], str(manifest.resolve()))
                self.assertEqual(len(make_loader(args.data_path, self.tok, config, args, False).dataset), 1)

    def test_empty_and_real_thinking(self):
        t = self.tok
        prompt = [dict(role="user", content="尺码")]
        for answer in ("XL", "<think>观察吊牌</think>\n\nXL"):
            ids = chat_ids(t, prompt + [dict(role="assistant", content=answer)])
            labels = find_assistant_label_mask(ids, max_len=2048, **assistant_markers(t))
            target = t.decode([v for v in labels if v != -100])
            if answer == "XL":
                prefill = chat_ids(t, prompt, generation=True)
                self.assertEqual(ids[:len(prefill)], prefill)
                self.assertEqual(labels[:len(prefill)], [-100]*len(prefill))
                self.assertEqual(target, "XL<|im_end|>\n")
            else:
                self.assertIn("观察吊牌", target)
                self.assertTrue(target.startswith("<think>"))

    def test_dpo_only_last_answer(self):
        t = self.tok
        turns = [dict(role="user", content="质检"), dict(role="assistant", content="检查吊牌"),
                 dict(role="user", content="尺码")]
        pair = {key: turns+[dict(role="assistant", content=answer)]
                for key, answer in [("chosen", "XL"), ("rejected", "L")]}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dpo.jsonl"
            path.write_text(json.dumps(pair))
            row = VLMDPODataset(path, t)[0]
            for key, answer in (("chosen", "XL"), ("rejected", "L")):
                expected = t.encode(answer+"<|im_end|>\n")
                self.assertEqual(row[key+"_len"], len(expected))
                self.assertEqual([v for v, mask in zip(row[key+"_ids"], row[key+"_mask"]) if mask], expected)

    def test_tags_control_2b_selection(self):
        tags = ["inbox", "background", "stable", "cotton", "llava-cot", "garment_ocr", "defect_box", "ChartQA"]
        self.assertEqual(list(map(category, tags)), ["vqa"]*4+["cot", "ocr", "box", "ocr"])
        with tempfile.TemporaryDirectory() as d:
            raw, data = Path(d)/"raw", Path(d)/"data"
            make_demo(raw)
            path = raw/"stage2.jsonl"
            rows = [dict(json.loads(line), source=tag) for line, tag in zip(path.read_text().splitlines(), tags)]
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            build(["--raw_vlm_dir", str(raw), "--out_dir", str(data), "--min_free_gib", "0",
                   "--val_ratio", "0", "--text_replay_ratio", "0", "--holdout_index", str(raw/"none")])
            selected = (data/"vlm_sft_2b_train.jsonl").read_text().splitlines()
            self.assertEqual(sorted(json.loads(line)["source"] for line in selected), sorted(tags[-3:]))
