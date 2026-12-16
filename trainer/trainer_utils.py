"""Shared training utilities for Jllama-Vision (Stage 0 LLM + Stage 1~3 VLM):
  - Differential 3-group AdamW optimizer builder (Projector / LLM / VisionTower)
  - Synchronous step-based cosine LR scheduler
  - Exact window-level valid-token gradient normalizer via torch._foreach_mul_ (fixes P0-5)
  - Atomic checkpoint saving & strict metadata resume validation
  - Sample-level resume progress resolver & throughput logger.
"""

import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(msg: str):
    if is_main_process():
        print(msg, flush=True)


def init_distributed_mode() -> int:
    if int(os.environ.get("RANK", -1)) == -1:
        return 0
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype: str, device: str) -> str:
    if dtype != "bfloat16" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return dtype
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(f"{torch.cuda.get_device_name(device)} does not support native bfloat16; falling back to float16")
    return "float16"


def unwrap_model(model: nn.Module) -> nn.Module:
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(raw, "_orig_mod", raw)


def log_model_params(model: nn.Module, label: str = "Model"):
    raw = unwrap_model(model)
    total = sum(p.numel() for p in raw.parameters())
    trainable = sum(p.numel() for p in raw.parameters() if p.requires_grad)
    Logger(
        f"[{label}] Total Params: {total:,} ({total / 1e6:.2f}M) | "
        f"Trainable: {trainable:,} ({trainable / 1e6:.2f}M, {trainable / max(1, total) * 100:.2f}%)"
    )


def get_lr(current_step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.03) -> float:
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return base_lr * (current_step / float(warmup))
    progress = min(1.0, max(0.0, (current_step - warmup) / float(max(1, total_steps - warmup))))
    return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


def step_differential_lr(optimizer: optim.Optimizer, global_opt_step: int, total_updates: int, warmup_ratio: float):
    for group in optimizer.param_groups:
        base_lr = group["base_lr"]
        group["lr"] = get_lr(global_opt_step, total_updates, base_lr, warmup_ratio=warmup_ratio)


def build_differential_optimizer(
    model: nn.Module,
    lr_llm: float = 2e-5,
    lr_proj: Optional[float] = None,
    lr_vit: Optional[float] = None,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> optim.AdamW:
    """Builds AdamW with up to 3 module LR tiers (Projector / LLM / VisionTower)
    and clean decay vs no_decay separation (excluding norms, biases, embeddings, scalar gates).
    """
    raw = unwrap_model(model)
    lr_proj = lr_llm if lr_proj is None else lr_proj
    lr_vit = lr_llm * 0.25 if lr_vit is None else lr_vit

    no_decay_keywords = ("norm", "bias", "embed", "pos", "mid_gate")
    buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {}
    lr_map = {"proj": lr_proj, "llm": lr_llm, "vit": lr_vit}

    seen_ptrs = set()
    for name, param in raw.named_parameters():
        if not param.requires_grad or param.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(param.data_ptr())

        if name.startswith("vision_proj."):
            tier = "proj"
        elif name.startswith("vision_tower."):
            tier = "vit"
        else:
            tier = "llm"

        use_decay = param.ndim >= 2 and not any(kw in name.lower() for kw in no_decay_keywords)
        buckets.setdefault((tier, use_decay), []).append(param)

    param_groups = []
    for (tier, use_decay), params in buckets.items():
        if not params:
            continue
        base_lr = lr_map[tier]
        param_groups.append(
            {
                "params": params,
                "lr": base_lr,
                "base_lr": base_lr,
                "weight_decay": weight_decay if use_decay else 0.0,
                "group_name": f"{tier}_{'decay' if use_decay else 'nodecay'}",
            }
        )
    if not param_groups:
        raise RuntimeError("No trainable parameters found when building optimizer.")
    # Avoid a second parameter-sized temporary during the optimizer step.
    fused = all(p.is_cuda for group in param_groups for p in group["params"])
    return optim.AdamW(param_groups, betas=betas, fused=fused)


def normalize_accumulated_grads(model: nn.Module, window_valid_tokens: float) -> float:
    """Normalizes accumulated `reduction='sum'` gradients by the exact total valid supervised tokens
    across the entire accumulation window (fixes P0-5 micro-batch token-count weighting bias).
    """
    denom = float(window_valid_tokens)
    if dist.is_initialized():
        t = torch.tensor([denom], dtype=torch.float64, device=next(model.parameters()).device)
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
        denom = float(t.item())
    denom = max(denom, 1.0)
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if grads:
        torch._foreach_mul_(grads, 1.0 / denom)
    return denom


def _cpu_state(model, dtype=None):
    # Reuse storage for tied input/output weights after conversion to CPU.
    tensors = {}
    result = {}
    for name, tensor in model.state_dict().items():
        key = (tensor.data_ptr(), tensor.size(), tensor.stride(), tensor.dtype)
        if key not in tensors:
            target = dtype if tensor.is_floating_point() and dtype else tensor.dtype
            tensors[key] = tensor.detach().to(device="cpu", dtype=target)
        result[name] = tensors[key]
    return result


def save_weights(model: nn.Module, ckp_path: str, dtype: Optional[torch.dtype] = None):
    """Preserve FP32 master weights by default, including tied embeddings."""
    ckp_path = os.fspath(ckp_path)
    os.makedirs(os.path.dirname(os.path.abspath(ckp_path)), exist_ok=True)
    raw = unwrap_model(model)
    sd = _cpu_state(raw, dtype)
    tmp = ckp_path + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, ckp_path)
    del sd


def build_run_meta(config, args, stage_tag: str) -> Dict[str, Any]:
    data_real = (
        os.path.realpath(args.data_path)
        if getattr(args, "data_path", None) and os.path.exists(args.data_path)
        else getattr(args, "data_path", "")
    )
    data_size = os.path.getsize(data_real) if data_real and os.path.exists(data_real) else -1
    return {
        "stage_tag": stage_tag,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "vocab_size": config.vocab_size,
        "max_seq_len": getattr(args, "max_seq_len", None),
        "batch_size": getattr(args, "batch_size", None),
        "accumulation_steps": getattr(args, "accumulation_steps", 1),
        "unfreeze_vit_layers": getattr(args, "unfreeze_vit_layers", None),
        "data_path": data_real,
        "data_size": data_size,
    }


def vlm_checkpoint(
    config,
    weight_name: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[optim.Optimizer] = None,
    epoch: int = 0,
    step: int = 0,
    save_dir: str = "../checkpoints",
    meta: Optional[Dict[str, Any]] = None,
    expected_meta: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> Optional[Dict[str, Any]]:
    os.makedirs(save_dir, exist_ok=True)
    resume_path = os.path.join(save_dir, f"{weight_name}_{config.hidden_size}_resume.pth")

    if model is not None:
        raw = unwrap_model(model)
        state_dict = _cpu_state(raw)
        payload = {
            "model": state_dict,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "step": step,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "meta": meta,
        }
        for k, val in kwargs.items():
            if val is not None:
                payload[k] = val.state_dict() if hasattr(val, "state_dict") else val
        tmp = resume_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, resume_path)
        del state_dict, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None

    if not os.path.exists(resume_path):
        return None
    ckp = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
    saved_meta = ckp.get("meta")
    if expected_meta is not None and saved_meta is not None:
        strict_keys = ("stage_tag", "hidden_size", "num_hidden_layers", "vocab_size", "max_seq_len", "data_size")
        mismatches = [
            f"{k}: saved={saved_meta.get(k)!r} vs current={expected_meta.get(k)!r}"
            for k in strict_keys
            if saved_meta.get(k) != expected_meta.get(k)
        ]
        if mismatches:
            raise ValueError(
                f"Resume checkpoint {resume_path} metadata mismatch:\n  "
                + "\n  ".join(mismatches)
                + "\nPass --from_resume 0 or clear old checkpoint to start with new config."
            )
    saved_ws = ckp.get("world_size", 1)
    cur_ws = dist.get_world_size() if dist.is_initialized() else 1
    if saved_ws != cur_ws:
        ckp["step"] = ckp["step"] * saved_ws // cur_ws
        if ckp.get("samples_seen") is not None:
            ckp["samples_seen"] = int(ckp["samples_seen"]) * saved_ws // cur_ws
    return ckp


class SkipBatchSampler(Sampler[List[int]]):
    def __init__(self, sampler, batch_size: int, skip_samples: int = 0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_samples = max(0, int(skip_samples))

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            if skipped < self.skip_samples:
                skipped += 1
                continue
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def __len__(self) -> int:
        rem = max(0, len(self.sampler) - self.skip_samples)
        return (rem + self.batch_size - 1) // self.batch_size


def resolve_resume_progress(ckp_data: Optional[Dict], dataset_len: int, batch_size: int, accum: int) -> Tuple[int, int]:
    if not ckp_data:
        return 0, 0
    saved_step = int(ckp_data.get("step", 0) or 0)
    saved_samples = ckp_data.get("samples_seen")
    if saved_step <= 0 and not saved_samples:
        return 0, 0
    saved_meta = ckp_data.get("meta") or {}
    saved_bs = int(saved_meta.get("batch_size") or batch_size)
    saved_accum = int(saved_meta.get("accumulation_steps") or accum)
    skip_samples = min(dataset_len, int(saved_samples) if saved_samples is not None else saved_step * saved_bs)
    if saved_bs == batch_size and saved_accum == accum and saved_step > 0 and saved_step % accum == 0:
        start_step = saved_step
    else:
        virtual_opt = round(skip_samples / max(1, batch_size * accum))
        start_step = virtual_opt * accum
    return skip_samples, start_step
