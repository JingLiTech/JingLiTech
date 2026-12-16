"""One-stage stress test on synthetic full-length batches. Never saves the optimizer or model."""
import argparse
import time
import torch

from model.weights import load_tokenizer, config_for, initialize
from trainer.train import STAGES, amp, prepare_model, supervised
from trainer.train_vlm_dpo import dpo_step
from trainer.trainer_utils import build_differential_optimizer


def make_batch(c, args):
    tiles = [] if args.text_only else ([1] if args.stage == "1" else ([5, 1] if args.two_images else [5]))
    n = sum(tiles) * args.batch_size
    if n > args.max_tiles_per_microbatch:
        raise ValueError("Microbatch exceeds the configured tile cap")
    slots = [s for k in tiles for s in ([0] if k == 1 else [0, 5, 6, 7, 8])]
    pixels = torch.randn(n, 3, c.vision_image_size, c.vision_image_size, device=args.device) if n else None
    slots = torch.tensor(slots * args.batch_size, device=args.device) if n else None
    prefix = []
    for k in tiles:
        prefix += [c.vision_bos_token_id] + [c.image_token_id] * (c.tokens_per_tile*k) + [c.vision_eos_token_id]
    if args.max_seq_len <= len(prefix):
        raise ValueError("Not enough room for supervised tokens")
    ids = torch.randint(100, 2000, (args.batch_size, args.max_seq_len), device=args.device)
    ids[:, :len(prefix)] = torch.tensor(prefix, device=args.device)
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    if args.stage != "3":
        return dict(input_ids=ids, labels=labels, pixel_values=pixels, tile_slots=slots,
                    image_token_count=n * c.tokens_per_tile)
    other = ids.clone()
    other[:, -1] += 1
    mask = labels.ne(-100)
    return dict(chosen_input_ids=ids, rejected_input_ids=other, chosen_loss_mask=mask, rejected_loss_mask=mask,
                shared_pixel_values=pixels, shared_tile_slots=slots, valid=torch.ones(args.batch_size, device=args.device),
                image_token_count=2 * n * c.tokens_per_tile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="1")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--max_seq_len", type=int)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--max_tiles_per_microbatch", type=int, default=12)
    parser.add_argument("--llm_grad_checkpoint", type=int, choices=(0, 1), default=1)
    image_mode = parser.add_mutually_exclusive_group()
    image_mode.add_argument("--two_images", action="store_true")
    image_mode.add_argument("--text_only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(beta=0.15, length_norm=0, nll_loss_coef=0.05)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.max_tiles_per_microbatch, args.chunk_size) <= 0 or args.warmup_steps < 0:
        parser.error("Use positive step, batch, tile and chunk sizes, and nonnegative warmup steps")
    if args.stage == "1" and args.text_only:
        parser.error("Stage 1 requires image-caption batches")
    args.max_seq_len = args.max_seq_len or (640 if args.stage == "1" else 2048)
    gpu = torch.device(args.device).type == "cuda"
    c = config_for(load_tokenizer())
    model, ref = prepare_model(initialize(c), args.stage, args.device, bool(args.llm_grad_checkpoint))
    opt = build_differential_optimizer(model, lr_llm=1e-7)
    batch = make_batch(c, args)
    for step in range(args.warmup_steps + args.steps):
        if step == args.warmup_steps:
            if gpu:
                torch.cuda.synchronize(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
            start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        with amp(args.device):
            if ref is None:
                y = supervised(model, batch, args)
                loss = y.loss_sum / y.valid_tokens
            else:
                loss, _ = dpo_step(model, ref, batch, args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    if gpu:
        torch.cuda.synchronize(args.device)
        print("Peak allocated / reserved GiB:", torch.cuda.max_memory_allocated(args.device) / 2**30,
              torch.cuda.max_memory_reserved(args.device) / 2**30)
    print(f"stage={args.stage} steps={args.steps} samples/s={args.steps*args.batch_size/(time.monotonic()-start):.2f}")


if __name__ == "__main__":
    main()
