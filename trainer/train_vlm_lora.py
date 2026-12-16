"""Lightweight Multimodal LoRA Fine-Tuning for Jllama-Vision (domain adaptation, e.g. medical/industrial OCR)."""

import argparse
import math
import os
import sys
import time
from contextlib import nullcontext
from functools import partial

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader
from pathlib import Path
from model.weights import ROOT, QWEN_DIR, config_for, load_tokenizer, initialize

from dataset.vlm_dataset import DynamicTileBatchSampler, VLMDataset, vlm_collate_fn
from model.model_lora import apply_lora, mark_only_lora_trainable, save_lora
from model.model_vlm import DynamicAnyResProcessor
from trainer.stage_weights import select_weights
from trainer.trainer_utils import (
    Logger,
    build_differential_optimizer,
    log_model_params,
    normalize_accumulated_grads,
    resolve_dtype,
    setup_seed,
    step_differential_lr,
)

def main():
    parser = argparse.ArgumentParser(description="Jllama-Vision Multimodal LoRA Fine-Tuning")
    parser.add_argument("--save_dir", type=str, default=str(ROOT / "out"))
    parser.add_argument("--tokenizer_dir", type=str, default=str(QWEN_DIR))
    parser.add_argument("--from_weight", type=str)
    parser.add_argument("--lora_name", type=str, default="lora_domain")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_scope", type=str, default="llm+projector", choices=["llm", "projector", "llm+projector", "all"])
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--images_root", type=str, default=str(ROOT / "dataset/images"))
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    setup_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer_dir)
    vlm_cfg = config_for(tokenizer, args.tokenizer_dir)
    args.dtype = resolve_dtype(args.dtype, args.device)
    amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = (
        nullcontext() if torch.device(args.device).type == "cpu" else torch.amp.autocast("cuda", dtype=amp_dtype)
    )

    if not args.from_weight:
        base_p = select_weights(args.save_dir, "vlm_dpo")
    elif args.from_weight.endswith(".pth"):
        base_p = Path(args.from_weight)
    else:
        base_p = Path(args.save_dir) / f"{args.from_weight}_{vlm_cfg.hidden_size}.pth"
    model = initialize(vlm_cfg, checkpoint=base_p)
    if torch.device(args.device).type == "cuda":
        for p in model.parameters():
            p.data = p.data.to(dtype=amp_dtype)
    model.to(args.device)

    adapted = apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha, scope=args.lora_scope)
    mark_only_lora_trainable(model)
    model.train()
    model.gradient_checkpointing_enable(vit=args.lora_scope == "all", llm=True)
    Logger(f"[LoRA] Injected {adapted} LoRA adapters (rank={args.lora_rank}, scope={args.lora_scope})")
    log_model_params(model, "Jllama-Vision-LoRA")

    processor = DynamicAnyResProcessor(image_size=vlm_cfg.vision_image_size, tokens_per_tile=vlm_cfg.tokens_per_tile)
    train_ds = VLMDataset(args.data_path, tokenizer, image_root=args.images_root, processor=processor, max_length=args.max_seq_len)
    if args.lora_scope == "projector" and 0 in train_ds.approx_tiles:
        parser.error("Projector-only LoRA requires image examples. Remove text replay from this dataset.")
    collate_fn = partial(vlm_collate_fn, pad_token_id=tokenizer.pad_token_id or 0, max_length=args.max_seq_len)
    optimizer = build_differential_optimizer(model, lr_llm=args.learning_rate, lr_proj=args.learning_rate,
                                             lr_vit=args.learning_rate)

    for epoch in range(args.epochs):
        sampler = DynamicTileBatchSampler(
            train_ds.approx_lengths, train_ds.approx_tiles, batch_size=args.batch_size, seed=args.seed, epoch=epoch
        )
        loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=2, collate_fn=collate_fn)
        iters = len(loader)
        updates_per_ep = math.ceil(iters / args.accumulation_steps)
        tot_updates = args.epochs * updates_per_ep
        win_toks = 0.0
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()

        for step, batch in enumerate(loader, start=1):
            ids = batch["input_ids"].to(args.device)
            lbs = batch["labels"].to(args.device)
            pv = batch["pixel_values"].to(args.device) if batch["pixel_values"] is not None else None
            slots = batch["tile_slots"].to(args.device) if batch["tile_slots"] is not None else None

            win_end = min(((step - 1) // args.accumulation_steps + 1) * args.accumulation_steps, iters)
            is_upd = step == win_end
            opt_step = epoch * updates_per_ep + ((step - 1) // args.accumulation_steps + 1)
            step_differential_lr(optimizer, opt_step, tot_updates, warmup_ratio=0.05)

            with autocast_ctx:
                res = model(input_ids=ids, pixel_values=pv, tile_slots=slots, labels=lbs, loss_reduction="sum",
                            image_token_count=int(batch["input_ids"].eq(vlm_cfg.image_token_id).sum()))
            res.loss_sum.backward()
            win_toks += int(batch["supervised_tokens"])

            if is_upd:
                normalize_accumulated_grads(model, win_toks)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                win_toks = 0.0

            if step % 20 == 0 or step == iters:
                avg_l = float(res.loss_sum.item()) / max(1, int(batch["supervised_tokens"]))
                Logger(f"[LoRA] Ep[{epoch+1}/{args.epochs}]({step}/{iters}) loss={avg_l:.4f} ({time.time()-t0:.1f}s)")

        out_lora = os.path.join(args.save_dir, f"{args.lora_name}_{vlm_cfg.hidden_size}.pth")
        save_lora(model, out_lora)
        Logger(f"[LoRA] Saved adapter weights -> {out_lora}")


if __name__ == "__main__":
    main()
