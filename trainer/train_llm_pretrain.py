"""Stage 0A: Jllama-498M (1280x24) Pure-Text Pretraining from Scratch (Two-Phase Context Curriculum):
  - Phase 0A-1: seq_len=512  (--from_weight none, lr=4e-4 -> 4e-5)
  - Phase 0A-2: seq_len=2048 (--from_weight llm_pretrain_0a1_best, lr=6e-5 -> 1e-5, context extension)
"""

import argparse
import json
import math
import os
import sys
import time
import warnings
from contextlib import nullcontext

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers import AutoTokenizer

from dataset.vlm_dataset import PackedPretrainDataset
from model.model_jllama import JllamaConfig, JllamaForCausalLM
from trainer.trainer_utils import (
    Logger,
    SkipBatchSampler,
    build_differential_optimizer,
    build_run_meta,
    init_distributed_mode,
    is_main_process,
    log_model_params,
    normalize_accumulated_grads,
    resolve_dtype,
    resolve_resume_progress,
    save_weights,
    setup_seed,
    step_differential_lr,
    unwrap_model,
    vlm_checkpoint,
)

warnings.filterwarnings("ignore")


@torch.no_grad()
def evaluate_pretrain(model, val_ds, slices_meta, args, autocast_ctx):
    raw = unwrap_model(model)
    was_train = raw.training
    raw.eval()

    def _eval_subset(ds_sub):
        loader = DataLoader(ds_sub, batch_size=min(args.batch_size, 16), shuffle=False, num_workers=2)
        tot_nll, tot_tok = 0.0, 0
        for idx, (x_ids, y_lbs) in enumerate(loader):
            if args.eval_max_batches > 0 and idx >= args.eval_max_batches:
                break
            x_ids = x_ids.to(args.device, non_blocking=True)
            y_lbs = y_lbs.to(args.device, non_blocking=True)
            with autocast_ctx:
                out = raw(input_ids=x_ids, labels=y_lbs, loss_reduction="sum")
            tot_nll += float(out.loss_sum.item())
            tot_tok += int(out.valid_tokens.item())
        avg = tot_nll / max(1, tot_tok)
        return avg, math.exp(min(avg, 20.0)), tot_tok

    overall_loss, overall_ppl, overall_tok = _eval_subset(val_ds)
    slice_msg = []
    for sname, (s_beg, s_end) in (slices_meta or {}).items():
        if s_end > s_beg and s_end <= len(val_ds):
            sl_loss, sl_ppl, _ = _eval_subset(Subset(val_ds, list(range(s_beg, s_end))))
            slice_msg.append(f"{sname}={sl_ppl:.2f}")
    if was_train:
        raw.train()
    return overall_loss, overall_ppl, overall_tok, ", ".join(slice_msg)


def main():
    parser = argparse.ArgumentParser(description="Stage 0A: Jllama Language Backbone Pretraining from Scratch")
    parser.add_argument("--save_dir", type=str, default="../out")
    parser.add_argument("--checkpoint_dir", type=str, default="../checkpoints")
    parser.add_argument("--tokenizer_dir", type=str, default="../model")
    parser.add_argument("--save_weight", type=str, default="llm_pretrain_0a1")
    parser.add_argument("--from_weight", type=str, default="none", help="none for Stage 0A-1; 0a1 weight for 0A-2")
    parser.add_argument("--from_resume", type=int, default=1, choices=[0, 1])
    parser.add_argument("--data_path", type=str, default="../dataset/packed/pretrain_0a1_train_512.bin")
    parser.add_argument("--val_data_path", type=str, default="../dataset/packed/pretrain_0a1_val_512.bin")
    parser.add_argument("--val_meta_path", type=str, default="../dataset/packed/pretrain_val_meta.json")
    parser.add_argument("--hidden_size", type=int, default=1280)
    parser.add_argument("--num_hidden_layers", type=int, default=24)
    parser.add_argument("--num_attention_heads", type=int, default=10)
    parser.add_argument("--num_key_value_heads", type=int, default=5)
    parser.add_argument("--intermediate_size", type=int, default=4032)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=4e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--grad_checkpoint", type=int, default=0, choices=[0, 1])
    parser.add_argument("--use_compile", type=int, default=0, choices=[0, 1])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=2000)
    parser.add_argument("--save_interval", type=int, default=2000)
    parser.add_argument("--eval_max_batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    os.makedirs(args.save_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    lm_cfg = JllamaConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        intermediate_size=args.intermediate_size,
        vocab_size=len(tokenizer),
    )
    run_meta = build_run_meta(lm_cfg, args, stage_tag="stage0a_pretrain")
    ckp_data = (
        vlm_checkpoint(lm_cfg, weight_name=args.save_weight, save_dir=args.checkpoint_dir, expected_meta=run_meta)
        if args.from_resume == 1
        else None
    )

    args.dtype = resolve_dtype(args.dtype, args.device)
    amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = (
        nullcontext() if torch.device(args.device).type == "cpu" else torch.amp.autocast("cuda", dtype=amp_dtype)
    )

    model = JllamaForCausalLM(lm_cfg).to(args.device)
    if args.from_weight != "none" and not ckp_data:
        w_path = os.path.join(args.save_dir, f"{args.from_weight}_{lm_cfg.hidden_size}.pth")
        model.load_state_dict(torch.load(w_path, map_location=args.device), strict=True)
        Logger(f"[Stage 0A] Initialized from {w_path}")
    if args.grad_checkpoint == 1:
        model.gradient_checkpointing_enable()
    log_model_params(model, "Jllama-Stage0A")

    train_ds = PackedPretrainDataset(args.data_path, max_length=args.max_seq_len, pad_token_id=tokenizer.pad_token_id)
    Logger(f"[Stage 0A] Packed blocks: {len(train_ds):,} x {args.max_seq_len} = {len(train_ds)*args.max_seq_len:,} tokens")

    val_ds, val_slices = None, {}
    if args.val_data_path and os.path.exists(args.val_data_path):
        val_ds = PackedPretrainDataset(
            args.val_data_path, max_length=args.max_seq_len, pad_token_id=tokenizer.pad_token_id
        )
        if args.val_meta_path and os.path.exists(args.val_meta_path):
            val_slices = json.load(open(args.val_meta_path, "r", encoding="utf-8")).get("slices", {})

    optimizer = build_differential_optimizer(model, lr_llm=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "float16"))

    start_epoch, best_val_loss = 0, float("inf")
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        if ckp_data.get("scaler"):
            scaler.load_state_dict(ckp_data["scaler"])
        start_epoch = ckp_data["epoch"]
        best_val_loss = ckp_data.get("best_val_loss", float("inf"))
        Logger(f"[Stage 0A] Resumed from epoch={start_epoch}, step={ckp_data.get('step')}, best_val={best_val_loss:.4f}")

    if args.use_compile == 1:
        model = torch.compile(model)
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    accum = args.accumulation_steps

    for epoch in range(start_epoch, args.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        setup_seed(args.seed + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        active_sampler = train_sampler or indices
        skip_samples, start_step = (
            resolve_resume_progress(ckp_data, len(active_sampler), args.batch_size, accum)
            if (epoch == start_epoch and ckp_data)
            else (0, 0)
        )
        batch_sampler = SkipBatchSampler(active_sampler, args.batch_size, skip_samples=skip_samples)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        iters = len(loader) + start_step
        updates_per_epoch = math.ceil(iters / accum)
        total_updates = args.epochs * updates_per_epoch

        t_start = time.time()
        window_nll_sum = 0.0
        window_valid_toks = 0.0
        log_nll_sum, log_tok_sum, proc_tok_since_start = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
            input_ids = input_ids.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)

            win_start = ((step - 1) // accum) * accum + 1
            win_end = min(win_start + accum - 1, iters)
            is_update_step = step == win_end
            epoch_opt_step = (step - 1) // accum + 1
            global_opt_step = epoch * updates_per_epoch + epoch_opt_step

            step_differential_lr(optimizer, global_opt_step, total_updates, args.warmup_ratio)
            sync_ctx = (
                model.no_sync()
                if (isinstance(model, DistributedDataParallel) and not is_update_step)
                else nullcontext()
            )
            with sync_ctx:
                with autocast_ctx:
                    res = model(input_ids=input_ids, labels=labels, loss_reduction="sum")
                    loss_for_bwd = res.loss_sum + res.aux_loss * res.valid_tokens.clamp_min(1)
                scaler.scale(loss_for_bwd).backward()

            n_valid = float(res.valid_tokens.item())
            nll_val = float(res.loss_sum.item())
            window_nll_sum += nll_val
            window_valid_toks += n_valid
            log_nll_sum += nll_val
            log_tok_sum += int(n_valid)
            proc_tok_since_start += input_ids.numel()

            if is_update_step:
                scaler.unscale_(optimizer)
                normalize_accumulated_grads(model, window_valid_toks)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                window_nll_sum = 0.0
                window_valid_toks = 0.0

            if step % args.log_interval == 0 or step == iters:
                elapsed = max(time.time() - t_start, 1e-6)
                avg_loss = log_nll_sum / max(1, log_tok_sum)
                tok_s = proc_tok_since_start / elapsed
                cur_lr = optimizer.param_groups[0]["lr"]
                Logger(
                    f"[Stage0A] Epoch[{epoch+1}/{args.epochs}]({step}/{iters} | opt:{epoch_opt_step}/{updates_per_epoch}) "
                    f"loss={avg_loss:.4f} ppl={math.exp(min(avg_loss, 20.0)):.2f} lr={cur_lr:.7f} tok/s={tok_s:.0f}"
                )
                log_nll_sum, log_tok_sum = 0.0, 0

            if is_update_step and is_main_process():
                if val_ds is not None and args.eval_interval > 0 and (
                    epoch_opt_step % args.eval_interval == 0 or step == iters
                ):
                    v_loss, v_ppl, v_toks, sl_str = evaluate_pretrain(model, val_ds, val_slices, args, autocast_ctx)
                    Logger(
                        f"[Val Stage0A] opt={global_opt_step} | val_loss={v_loss:.4f}, val_ppl={v_ppl:.2f} "
                        f"({v_toks:,} toks) [{sl_str}]"
                    )
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_p = os.path.join(args.save_dir, f"{args.save_weight}_best_{lm_cfg.hidden_size}.pth")
                        save_weights(model, best_p, dtype=torch.bfloat16)
                        Logger(f"  -> New best Stage 0A checkpoint saved: {best_p}")

                if epoch_opt_step % args.save_interval == 0 or step == iters:
                    save_ep = epoch + 1 if step == iters else epoch
                    save_st = 0 if step == iters else step
                    seen = 0 if step == iters else min(len(active_sampler), skip_samples + (step - start_step) * args.batch_size)
                    vlm_checkpoint(
                        lm_cfg,
                        weight_name=args.save_weight,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        epoch=save_ep,
                        step=save_st,
                        save_dir=args.checkpoint_dir,
                        meta=run_meta,
                        best_val_loss=best_val_loss,
                        samples_seen=seen,
                    )
                    if step == iters:
                        fin_p = os.path.join(args.save_dir, f"{args.save_weight}_{lm_cfg.hidden_size}.pth")
                        save_weights(model, fin_p, dtype=torch.bfloat16)
                        Logger(f"[Stage0A] Epoch {epoch+1} finished -> {fin_p}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
