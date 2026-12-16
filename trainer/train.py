"""Single-GPU Qwen3/SigLIP2 alignment, progressive SFT and preference training."""
import argparse
import copy
import hashlib
import warnings
import itertools
import math
import os
import signal
import time
from collections import defaultdict
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.vlm_dataset import (DynamicTileBatchSampler, VLMDataset, VLMDPODataset,
                                 vlm_collate_fn, vlm_dpo_collate_fn, category)
from model.model_vlm import DynamicAnyResProcessor
from model.weights import ROOT, QWEN_DIR, VISION_FILE, config_for, initialize, load_tokenizer
from trainer.stage_weights import record_selection, select_weights, signature
from trainer.train_vlm_dpo import dpo_step
from trainer.trainer_utils import (build_differential_optimizer, log_model_params, normalize_accumulated_grads,
                                   save_weights, setup_seed, step_differential_lr, vlm_checkpoint)

# output prefix, source stage, microbatch, accumulation, projector/LLM/ViT peak LR
STAGES = {
    "1":  ("vlm_pretrain", None, 8, 16, 1e-3, 0., 0.),
    "2a": ("vlm_sft_2a", "1", 2, 48, 1e-4, 1e-5, 0.),
    "2b": ("vlm_sft_2b", "2a", 1, 96, 2e-5, 5e-6, 2e-6),
    "2c": ("vlm_sft_2c", "2b", 1, 96, 1e-5, 2e-6, 5e-7),
    "3":  ("vlm_dpo", "2b", 1, 32, 2e-7, 2e-7, 0.),
}

# Microbatch and accumulation measured on the RTX 4090 with 48 GiB.
RTX4090_48GB = {
    "1": (16, 8),
    "2a": (4, 24),
    "2b": (4, 24),
    "2c": (2, 48),
    "3": (2, 16),
}


def runtime_defaults(stage, device):
    _, _, batch, accumulation, *_ = STAGES[stage]
    tiles, chunk, workers, checkpoint = 12, 128, 2, 1
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(device)
        if "RTX 4090" in gpu.name.upper() and gpu.total_memory >= 46 * (1 << 30):
            batch, accumulation = RTX4090_48GB[stage]
            tiles = batch * (1 if stage == "1" else 5)
            chunk, workers, checkpoint = 512, 8, 0
    return dict(batch_size=batch, accumulation_steps=accumulation, max_tiles_per_microbatch=tiles,
                chunk_size=chunk, num_workers=workers, llm_grad_checkpoint=checkpoint)


def options(default_stage=None, argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    stage_arg = pre.add_argument("--stage", choices=STAGES, default=default_stage)
    pre.add_argument("--unfreeze_vit_layers", type=int, choices=[0, 6, 24])
    known, _ = pre.parse_known_args(argv)
    stage_arg.required = not default_stage
    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    stage = known.stage or "1"
    if known.unfreeze_vit_layers is not None:
        if not stage.startswith("2"):
            p.error("Only Stage 2 may unfreeze the vision tower")
        stage = {0: "2a", 6: "2b", 24: "2c"}[known.unfreeze_vit_layers]
    prefix, previous, _, _, proj, llm, vit = STAGES[stage]
    p.add_argument("--save_dir", type=Path, default=ROOT / "out")
    p.add_argument("--checkpoint_dir", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--tokenizer_dir", "--qwen_dir", type=Path, default=QWEN_DIR)
    p.add_argument("--vision_weight_path", type=Path, default=VISION_FILE)
    p.add_argument("--from_weight", help="Full VLM checkpoint path or name relative to save_dir")
    p.add_argument("--save_weight", default=prefix)
    p.add_argument("--from_resume", type=int, choices=[0, 1], default=1)
    p.add_argument("--dataset_dir", type=Path, default=ROOT / "dataset")
    p.add_argument("--data_path", type=Path)
    p.add_argument("--val_data_path", type=Path)
    p.add_argument("--text_val_data_path", type=Path)
    p.add_argument("--images_root", type=Path)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    for k, v in dict(max_seq_len=640 if stage == "1" else 2048, seed=42, epochs=1,
                     eval_max_batches=0, log_interval=10, save_interval=400, eval_interval=200,
                     max_steps=0, calibrate_norm=1, length_norm=0).items():
        p.add_argument("--" + k, type=int, default=v)
    for name in ("batch_size", "accumulation_steps", "max_tiles_per_microbatch", "chunk_size", "num_workers"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--llm_grad_checkpoint", type=int, choices=(0, 1))
    rates = {"lr_proj": proj, "lr_llm": llm, "lr_vit": vit}
    for name in rates:
        p.add_argument("--" + name, type=float, help="Group peak LR, overrides --learning_rate")
    for k, v in dict(beta=0.15, nll_loss_coef=0.05,
                     warmup_ratio=0.03 if stage in ("1", "2a") else 0.05, grad_clip=1.).items():
        p.add_argument("--" + k, type=float, default=v)
    p.add_argument("--learning_rate", type=float, help="Peak LR for all trainable groups unless overridden")
    args = p.parse_args(argv)
    args.stage = stage
    for name, default in runtime_defaults(stage, args.device).items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    for name, default in rates.items():
        if getattr(args, name) is None:
            setattr(args, name, args.learning_rate if args.learning_rate is not None else default)
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(f"{name} must be finite and nonnegative")
    args.images_root = args.images_root or args.dataset_dir / "images"
    training = "vlm_sft_2b" if stage == "2c" else prefix
    validation = "vlm_sft" if stage.startswith("2") else prefix
    args.data_path = args.data_path or args.dataset_dir / f"{training}_train.jsonl"
    args.val_data_path = args.val_data_path or args.dataset_dir / "val" / f"{validation}_val.jsonl"
    if stage.startswith("2") and not args.text_val_data_path:
        args.text_val_data_path = args.dataset_dir / "val/llm_sft_val.jsonl"
    if min(args.epochs, args.batch_size, args.accumulation_steps, args.max_seq_len, args.chunk_size,
           args.max_tiles_per_microbatch, args.log_interval, args.save_interval, args.eval_interval) <= 0:
        p.error("Training sizes and intervals must be positive")
    if args.num_workers < 0:
        p.error("--num_workers must be nonnegative")
    if stage == "1" and args.from_weight:
        p.error("Stage 1 loads --qwen_dir and --vision_weight_path directly")
    if previous and not args.from_weight:
        args.from_weight = pick_checkpoint(args.save_dir, previous)
    elif args.from_weight:
        args.from_weight = Path(args.from_weight) if args.from_weight.endswith(".pth") else (
            args.save_dir / f"{args.from_weight}_1024.pth")
    return args


def pick_checkpoint(directory, stage):
    return select_weights(directory, STAGES[stage][0])


def prepare_model(model, stage, device, grad_checkpoint=True):
    model.configure_stage(stage, grad_checkpoint)
    if torch.device(device).type == "cuda":
        for param in model.parameters():
            if not param.requires_grad:
                param.data = param.data.bfloat16()
    # Copy before resuming a policy. The reference is always the original SFT checkpoint.
    reference = None
    if stage == "3":
        reference = copy.deepcopy(model, {id(model.vision_tower): model.vision_tower})
        reference.requires_grad_(False).eval()
        reference.gradient_checkpointing_disable()
        if torch.device(device).type == "cuda":
            # Match policy AMP exactly. In particular do not round RoPE frequencies or
            # norm scales or the embedding tied to lm_head. AMP casts the head at matmul.
            embedding = reference.get_input_embeddings().weight
            for layer in reference.modules():
                if isinstance(layer, torch.nn.Linear) and layer.weight is not embedding:
                    layer.weight.data = layer.weight.data.bfloat16()
        reference.to(device)
    return model.to(device), reference


def training_supplements(args):
    if not args.stage.startswith("2"):
        return {}
    stage = "2b" if args.stage == "2c" else args.stage
    main_path = args.dataset_dir / f"{STAGES[stage][0]}_train.jsonl"
    if args.data_path.resolve() != main_path.resolve():
        return {}
    supplements = {"identity_train": args.dataset_dir / "model_identity_sft.jsonl"}
    if stage == "2b":
        supplements["specialized_train"] = args.dataset_dir / "stage2b_specialized/train.jsonl"
    return {name: path for name, path in supplements.items() if path.is_file()}


def make_loader(path, tokenizer, config, args, training):
    dpo = args.stage == "3"
    supplements = tuple(training_supplements(args).values()) if training else ()
    processor = DynamicAnyResProcessor(config.vision_image_size, config.tokens_per_tile,
                                       config.max_tiles_per_image, config.max_tiles_per_sample,
                                       config.vis_hard_cap, config.gen_reserve_tokens)
    dataset = (VLMDPODataset if dpo else VLMDataset)(
        path, tokenizer, args.images_root, processor, args.max_seq_len, is_eval=not training,
        **({} if dpo else {"force_single_tile": args.stage == "1",
                           "supplemental_paths": supplements}))
    for path, start, end in zip(supplements, dataset.file_starts[1:], (*dataset.file_starts[2:], len(dataset))):
        print(f"Loaded {end - start} supplemental SFT samples from {path}", flush=True)
    sampler = DynamicTileBatchSampler(dataset.approx_lengths, dataset.approx_tiles, args.batch_size,
                                      args.max_tiles_per_microbatch, shuffle=training, seed=args.seed)
    collate = partial(vlm_dpo_collate_fn if dpo else vlm_collate_fn,
                      pad_token_id=tokenizer.pad_token_id, max_length=args.max_seq_len)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=args.num_workers,
                      pin_memory=torch.device(args.device).type == "cuda",
                      persistent_workers=not training and args.num_workers > 0)


def move(batch, device, image_token_id=None):
    non_blocking = torch.device(device).type == "cuda"
    moved = {k: v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v for k, v in batch.items()}
    if image_token_id is not None:
        keys = ("input_ids",) if "input_ids" in batch else ("chosen_input_ids", "rejected_input_ids")
        moved["image_token_count"] = sum(int(batch[k].eq(image_token_id).sum()) for k in keys)
    return moved


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if torch.device(device).type == "cuda" else nullcontext()


def supervised(model, b, args):
    return model(input_ids=b["input_ids"], labels=b["labels"], pixel_values=b["pixel_values"],
                 tile_slots=b["tile_slots"], loss_reduction="sum", chunk_size=args.chunk_size,
                 image_token_count=b.get("image_token_count"))


@torch.no_grad()
def evaluate(model, reference, loaders, args):
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    for kind, loader in loaders.items():
        for batch in itertools.islice(loader, args.eval_max_batches or None):
            b = move(batch, args.device, model.config.image_token_id)
            with amp(args.device):
                if reference is not None:
                    _, metrics = dpo_step(model, reference, b, args)
                    n = metrics["n_valid"]
                    sums["dpo_loss"] += metrics["dpo_loss"] * n
                    counts["dpo_loss"] += n
                    for i, margin in enumerate(metrics["margin_vec"].tolist()):
                        if not batch["valid"][i]:
                            continue
                        categories = ["pref_acc", "mm_pref_acc" if batch["is_multimodal"][i] else "text_pref_acc",
                                      "long_acc" if batch["chosen_len"][i] > batch["rejected_len"][i] else "short_acc"]
                        for group in categories:
                            counts[group] += 1
                            sums[group] += margin > 0
                    continue
                result = supervised(model, b, args)
                logps = result.token_logps.sum(dim=1).tolist()
                lengths = batch["labels"][:, 1:].ne(-100).sum(dim=1).tolist()
                for i, source in enumerate(b["sources"]):
                    for group in ([kind, category(source)] if kind == "mm" else [kind]):
                        sums[group] -= logps[i]
                        counts[group] += lengths[i]
    model.train()
    scores = {k: v / counts[k] for k, v in sums.items() if counts[k]}
    if reference is None:
        print("[Val PPL]", {k: round(math.exp(min(50, v)), 4) for k, v in scores.items()})
        score = 0.85 * scores["mm"] + 0.15 * scores.get("text", scores["mm"])
    else:
        print("[Val Stage3 DPO]", scores)
        score = scores["dpo_loss"]
    if not math.isfinite(score):
        raise RuntimeError("Non-finite validation loss")
    return score


def metadata(args, config):
    meta = {k: str(v) for k, v in vars(args).items() if k not in
            {"from_resume", "device", "num_workers", "save_interval", "log_interval", "eval_interval",
             "max_steps", "save_dir", "checkpoint_dir", "from_weight", "learning_rate"}}
    meta["supervision"] = "qwen3-skip-empty-think-v1"
    meta["architecture"] = [config.hidden_size, config.num_hidden_layers, config.vocab_size,
                            config.tokens_per_tile, config.image_token_id]
    files = {"train": args.data_path,
             "tokenizer": args.tokenizer_dir / "tokenizer.json",
             "template": args.tokenizer_dir / "tokenizer_config.json"}
    files.update(training_supplements(args))
    if args.stage == "1":
        files["language"] = args.tokenizer_dir / "model.safetensors"
        files["source"] = args.vision_weight_path
    else:
        # DPO must resume with the identical SFT reference, even after moving out/.
        sha = hashlib.sha256()
        with args.from_weight.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                sha.update(chunk)
        meta["source_sha256"] = sha.hexdigest()
    for name, path in (("validation", args.val_data_path), ("text_validation", args.text_val_data_path)):
        if path and path.is_file():
            files[name] = path
    for name, path in files.items():
        stat = path.stat()
        meta[name + "_file"] = [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
    return meta


def windows(loader, size, preference):
    # SFT normalizes after backward and can stream one microbatch at a time.
    # Only DPO needs both denominators before the first backward pass.
    batches = iter(loader)
    for _ in range(0, len(loader), size):
        window = itertools.islice(batches, size)
        yield list(window) if preference else window


def train(model, reference, loader, validation, args, meta, stop):
    config = model.config
    optimizer = build_differential_optimizer(model, args.lr_llm, args.lr_proj, args.lr_vit)
    optimizer.zero_grad(set_to_none=True)
    sampler = loader.batch_sampler
    state = dict(epoch=0, step=0, samples_seen=0, updates=0, best=float("inf"), best_signature=[])
    ckpt = dict(config=config, weight_name=args.save_weight, save_dir=args.checkpoint_dir)
    if args.from_resume:
        saved = vlm_checkpoint(**ckpt)
        if saved:
            if saved.get("meta") != meta:
                raise ValueError("Checkpoint settings or data changed. Use a new run or --from_resume 0.")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            state.update({key: saved[key] for key in state})
            print("Resuming", state)
            del saved
            if 0 < args.max_steps <= state["updates"] and state["epoch"] < args.epochs:
                print("Already at the requested optimizer step limit", args.max_steps)
                return False

    total_updates = 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        total_updates += math.ceil(len(loader) / args.accumulation_steps)
    out = args.save_dir / f"{args.save_weight}_{config.hidden_size}.pth"
    best = args.save_dir / f"{args.save_weight}_best_{config.hidden_size}.pth"
    if state["best_signature"] and signature(best) != state["best_signature"]:
        warnings.warn("Best checkpoint missing or replaced. Resetting the best validation score.")
        state.update(best=float("inf"), best_signature=[])
    record_selection(out)
    log_model_params(model, f"Stage {args.stage}")
    print("Peak learning rates", {g["group_name"]: g["base_lr"] for g in optimizer.param_groups})
    if args.stage == "1" and args.calibrate_norm and not state["updates"]:
        first = loader.dataset[0]
        if not first["pixel_values"].numel():
            raise ValueError("Stage 1 requires image-caption pairs")
        with torch.no_grad(), amp(args.device):
            features = model.extract_vision_features(first["pixel_values"].to(args.device))
            stats = model.vision_proj.calibrate_to_text_l2_norm(
                model.get_input_embeddings().weight, *features, first["tile_slots"].to(args.device))
            print("L2 calibration", stats)

    start = time.monotonic()
    tokens = 0
    for epoch in range(state["epoch"], args.epochs):
        sampler.set_epoch(epoch, skip_samples=state["samples_seen"])
        remaining = len(loader)
        for window in windows(loader, args.accumulation_steps, reference is not None):
            step_differential_lr(optimizer, state["updates"] + 1, total_updates, args.warmup_ratio)
            n_tokens, loss = 0, 0.
            if reference is not None:
                pairs = sum(int(b["valid"].sum()) for b in window)
                chosen = sum(int((b["chosen_len"] * b["valid"]).sum()) for b in window)
                if not pairs or not chosen:
                    raise ValueError("DPO window contains no valid pairs or chosen tokens")
            for batch in window:
                b = move(batch, args.device, config.image_token_id)
                with amp(args.device):
                    if reference is None:
                        result = supervised(model, b, args)
                        objective = result.loss_sum
                        n_tokens += int(batch["labels"][:, 1:].ne(-100).sum())
                        tokens += int(batch["non_pad_tokens"])
                        state["samples_seen"] += len(batch["input_ids"])
                    else:
                        objective, _ = dpo_step(model, reference, b, args, (pairs, chosen), return_metrics=False)
                        tokens += int(batch["chosen_len"].sum() + batch["rejected_len"].sum())
                        state["samples_seen"] += len(batch["valid"])
                loss = loss + objective.detach()
                objective.backward()
                state["step"] += 1
                remaining -= 1
            if reference is None:
                normalize_accumulated_grads(model, n_tokens)
                loss /= n_tokens
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state["updates"] += 1
            u = state["updates"]
            if not remaining:
                state.update(epoch=epoch + 1, step=0, samples_seen=0)
            if u % args.log_interval == 0 or u == 1 or not remaining:
                print(f"Stage {args.stage} epoch={epoch+1} opt={u}/{total_updates} loss={loss:.5f} "
                      f"tok/s={tokens/max(time.monotonic()-start, 1e-6):.0f}")
            if validation and not stop() and (u % args.eval_interval == 0 or not remaining):
                score = evaluate(model, reference, validation, args)
                if score < state["best"]:
                    state["best"] = score
                    save_weights(model, best)
                    state["best_signature"] = signature(best)
            paused = stop() or (0 < args.max_steps <= u and u < total_updates)
            if paused or not remaining or u % args.save_interval == 0:
                vlm_checkpoint(**ckpt, model=model, optimizer=optimizer, meta=meta, **state)
            if paused:
                print("Paused at optimizer boundary", u)
                return False
    save_weights(model, out)
    record_selection(out, state["best_signature"], completed=True)
    print("Finished", out)
    return True


def main(default_stage=None):
    args = options(default_stage)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise ValueError("This trainer runs on one GPU. Launch without torchrun.")
    if not args.data_path.is_file() or not args.data_path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty training data {args.data_path}. Run ./build_datasets.sh first.")
    print(f"Stage {args.stage} device={args.device} batch={args.batch_size} accumulation={args.accumulation_steps} "
          f"tile_cap={args.max_tiles_per_microbatch} chunk={args.chunk_size} workers={args.num_workers} "
          f"activation_checkpointing={args.llm_grad_checkpoint}", flush=True)
    setup_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.tokenizer_dir)
    config = config_for(tok, args.tokenizer_dir)
    meta = metadata(args, config)
    loader = make_loader(args.data_path, tok, config, args, True)
    validation = {}
    if args.val_data_path and args.val_data_path.is_file() and args.val_data_path.stat().st_size:
        validation["mm"] = make_loader(args.val_data_path, tok, config, args, False)
        if args.text_val_data_path and args.text_val_data_path.is_file() and args.text_val_data_path.stat().st_size:
            validation["text"] = make_loader(args.text_val_data_path, tok, config, args, False)
    else:
        print("No validation rows. Saving last checkpoint only.")
    model = initialize(config, args.tokenizer_dir, args.vision_weight_path, args.from_weight)
    model, reference = prepare_model(model, args.stage, args.device, args.llm_grad_checkpoint)
    flag = Path(os.environ["JLLAMA_STOP"]) if os.getenv("JLLAMA_STOP") else None
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    done = train(model, reference, loader, validation, args, meta,
                 lambda: stopping or (flag is not None and flag.exists()))
    if not done and not args.max_steps:
        raise SystemExit(75)


if __name__ == "__main__":
    main()
