"""Stage 0B: Jllama-498M (1280x24) Pure-Text Full SFT with:
  - 7-Bucket Dynamic Padding + LengthBucketBatchSampler (fixes P0-3, cutting padding waste >50%)
  - Window-level exact valid-token gradient normalization (fixes P0-5)
  - Three-metric throughput telemetry: processed_tok/s, non_pad_tok/s, supervised_tok/s.
"""

import argparse
import math
import os
import sys
import time
import warnings
from contextlib import nullcontext
from functools import partial

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.vlm_dataset import LengthBucketBatchSampler, TextSFTDataset, text_sft_collate_fn
from model.model_jllama import JllamaConfig, JllamaForCausalLM
from trainer.trainer_utils import (
    Logger,
    build_differential_optimizer,
    build_run_meta,
    init_distributed_mode,
    is_main_process,
    log_model_params,
    normalize_accumulated_grads,
    resolve_dtype,
    save_weights,
    setup_seed,
    step_differential_lr,
    unwrap_model,
    vlm_checkpoint,
)

warnings.filterwarnings("ignore")


@torch.no_grad()
def evaluate_llm_sft(model, val_loader, args, autocast_ctx):
    raw = unwrap_model(model)
    was_train = raw.training
    raw.eval()
    tot_nll, tot_tok = 0.0, 0
    for idx, batch in enumerate(val_loader):
        if args.eval_max_batches > 0 and idx >= args.eval_max_batches:
            break
        input_ids = batch["input_ids"].to(args.device, non_blocking=True)
        labels = batch["labels"].to(args.device, non_blocking=True)
        with autocast_ctx:
            out = raw(input_ids=input_ids, labels=labels, loss_reduction="sum")
        tot_nll += float(out.loss_sum.item())
        tot_tok += int(out.valid_tokens.item())
    if was_train:
        raw.train()
    avg = tot_nll / max(1, tot_tok)
    return avg, math.exp(min(avg, 20.0)), tot_tok


def main():
    parser = argparse.ArgumentParser(description="Stage 0B: Jllama-498M Pure-Text Full SFT")
    parser.add_argument("--save_dir", type=str, default="../out")
    parser.add_argument("--checkpoint_dir", type=str, default="../checkpoints")
    parser.add_argument("--tokenizer_dir", type=str, default="../model")
    parser.add_argument("--from_weight", type=str, default="llm_pretrain_0a2_best")
    parser.add_argument("--save_weight", type=str, default="llm_sft")
    parser.add_argument("--from_resume", type=int, default=1, choices=[0, 1])
    parser.add_argument("--data_path", type=str, default="../dataset/llm_sft_train.jsonl")
    parser.add_argument("--val_data_path", type=str, default="../dataset/val/llm_sft_val.jsonl")
    parser.add_argument("--hidden_size", type=int, default=1280)
    parser.add_argument("--num_hidden_layers", type=int, default=24)
    parser.add_argument("--num_attention_heads", type=int, default=10)
    parser.add_argument("--num_key_value_heads", type=int, default=5)
    parser.add_argument("--intermediate_size", type=int, default=4032)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_tokens_per_batch", type=int, default=16384)
    parser.add_argument("--use_dynamic_buckets", type=int, default=1, choices=[0, 1])
    parser.add_argument("--accumulation_steps", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=4e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--grad_checkpoint", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_compile", type=int, default=0, choices=[0, 1])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=1500)
    parser.add_argument("--save_interval", type=int, default=1500)
    parser.add_argument("--eval_max_batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    local_rank = init_distributed_mode()
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + rank)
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
    run_meta = build_run_meta(lm_cfg, args, stage_tag="stage0b_sft")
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
        Logger(f"[Stage 0B] Loaded base LLM weights from {w_path}")
    if args.grad_checkpoint == 1:
        model.gradient_checkpointing_enable()
    log_model_params(model, "Jllama-Stage0B")

    train_ds = TextSFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len, is_eval=False)
    collate_fn = partial(
        text_sft_collate_fn,
        pad_token_id=tokenizer.pad_token_id or 0,
        max_length=args.max_seq_len,
        use_dynamic_buckets=bool(args.use_dynamic_buckets),
    )

    val_loader = None
    if args.val_data_path and os.path.exists(args.val_data_path):
        val_ds = TextSFTDataset(args.val_data_path, tokenizer, max_length=args.max_seq_len, is_eval=True)
        val_loader = DataLoader(
            val_ds,
            batch_size=min(args.batch_size, 8),
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn,
        )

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
        Logger(f"[Stage 0B] Resumed epoch={start_epoch}, samples_seen={ckp_data.get('samples_seen', 0)}")

    if args.use_compile == 1:
        model = torch.compile(model)
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    accum = args.accumulation_steps
    for epoch in range(start_epoch, args.epochs):
        skip_samples = int(ckp_data.get("samples_seen", 0) or 0) if (epoch == start_epoch and ckp_data) else 0
        full_sampler = LengthBucketBatchSampler(
            train_ds.approx_lengths,
            batch_size=args.batch_size,
            max_tokens_per_batch=args.max_tokens_per_batch if args.use_dynamic_buckets else 0,
            shuffle=True,
            seed=args.seed,
            epoch=epoch,
            skip_samples=0,
            rank=rank,
            world_size=world_size,
        )
        total_iters_full = len(full_sampler)
        active_sampler = LengthBucketBatchSampler(
            train_ds.approx_lengths,
            batch_size=args.batch_size,
            max_tokens_per_batch=args.max_tokens_per_batch if args.use_dynamic_buckets else 0,
            shuffle=True,
            seed=args.seed,
            epoch=epoch,
            skip_samples=skip_samples,
            rank=rank,
            world_size=world_size,
        )
        start_step = total_iters_full - len(active_sampler)
        loader = DataLoader(
            train_ds, batch_sampler=active_sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
        )

        updates_per_epoch = math.ceil(total_iters_full / accum)
        total_updates = args.epochs * updates_per_epoch

        t_start = time.time()
        win_valid_toks = 0.0
        log_nll_sum, log_tok_sum = 0.0, 0
        proc_toks, nonpad_toks, sup_toks = 0, 0, 0
        samples_seen = skip_samples
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=start_step + 1):
            input_ids = batch["input_ids"].to(args.device, non_blocking=True)
            labels = batch["labels"].to(args.device, non_blocking=True)
            samples_seen += int(input_ids.size(0))

            win_start = ((step - 1) // accum) * accum + 1
            win_end = min(win_start + accum - 1, total_iters_full)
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
                    loss_bwd = res.loss_sum + res.aux_loss * res.valid_tokens.clamp_min(1)
                scaler.scale(loss_bwd).backward()

            n_val = float(res.valid_tokens.item())
            win_valid_toks += n_val
            log_nll_sum += float(res.loss_sum.item())
            log_tok_sum += int(n_val)
            proc_toks += int(batch["processed_tokens"].item())
            nonpad_toks += int(batch["non_pad_tokens"].item())
            sup_toks += int(batch["supervised_tokens"].item())

            if is_update_step:
                scaler.unscale_(optimizer)
                normalize_accumulated_grads(model, win_valid_toks)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                win_valid_toks = 0.0

            if step % args.log_interval == 0 or step == total_iters_full:
                elapsed = max(1e-6, time.time() - t_start)
                avg_loss = log_nll_sum / max(1, log_tok_sum)
                Logger(
                    f"[Stage0B] Ep[{epoch+1}/{args.epochs}]({step}/{total_iters_full} | opt:{epoch_opt_step}/{updates_per_epoch}) "
                    f"loss={avg_loss:.4f} lr={optimizer.param_groups[0]['lr']:.7f} | "
                    f"proc={proc_toks/elapsed:.0f} non_pad={nonpad_toks/elapsed:.0f} sup={sup_toks/elapsed:.0f} tok/s"
                )
                log_nll_sum, log_tok_sum = 0.0, 0

            if is_update_step and is_main_process():
                if val_loader is not None and args.eval_interval > 0 and (
                    epoch_opt_step % args.eval_interval == 0 or step == total_iters_full
                ):
                    v_loss, v_ppl, v_toks = evaluate_llm_sft(model, val_loader, args, autocast_ctx)
                    Logger(f"[Val Stage0B] opt={global_opt_step} | val_asst_loss={v_loss:.4f}, val_ppl={v_ppl:.2f} ({v_toks:,} toks)")
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_p = os.path.join(args.save_dir, f"{args.save_weight}_best_{lm_cfg.hidden_size}.pth")
                        save_weights(model, best_p, dtype=torch.bfloat16)
                        Logger(f"  -> New best Stage 0B LLM base saved: {best_p}")

                if epoch_opt_step % args.save_interval == 0 or step == total_iters_full:
                    save_ep = epoch + 1 if step == total_iters_full else epoch
                    save_st = 0 if step == total_iters_full else step
                    save_seen = 0 if step == total_iters_full else samples_seen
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
                        samples_seen=save_seen,
                    )
                    if step == total_iters_full:
                        fin_p = os.path.join(args.save_dir, f"{args.save_weight}_{lm_cfg.hidden_size}.pth")
                        save_weights(model, fin_p, dtype=torch.bfloat16)
                        Logger(f"[Stage0B] Finished -> {fin_p}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
