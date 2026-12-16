from typing import Iterable, Optional, Tuple
import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, lora_alpha: Optional[float] = None):
        super().__init__()
        self.rank = rank
        scaling = (rank if lora_alpha is None else lora_alpha) / float(rank)
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        nn.init.normal_(self.A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.B(self.A(x.to(self.A.weight.dtype))) * self.scaling.to(x.dtype)).to(x.dtype)


DEFAULT_TARGET_SUFFIXES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def apply_lora(
    model: nn.Module,
    rank: int = 16,
    lora_alpha: Optional[float] = 32.0,
    scope: str = "llm+projector",
    target_suffixes: Iterable[str] = DEFAULT_TARGET_SUFFIXES,
) -> int:
    """Applies LoRA adapters to linear projections within the requested scope:
    scope in {'llm', 'projector', 'llm+projector', 'all'}.
    """
    suffixes = tuple(target_suffixes)
    device = next(model.parameters()).device
    count = 0
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or hasattr(module, "lora") or ".lora." in name:
            continue
        if name.endswith("lm_head"):
            continue
        if not any(name.endswith(sfx) for sfx in suffixes):
            continue
        if scope == "llm" and not (name.startswith("llm.") or name.startswith("model.")):
            continue
        if scope == "projector" and not name.startswith("vision_proj."):
            continue
        if scope == "llm+projector" and name.startswith("vision_tower."):
            continue

        lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(device)
        setattr(module, "lora", lora)
        orig_forward = module.forward

        def forward_with_lora(x, base_fn=orig_forward, lora_fn=lora):
            return base_fn(x) + lora_fn(x)

        module.forward = forward_with_lora
        count += 1
    return count


def mark_only_lora_trainable(model: nn.Module) -> int:
    for name, param in model.named_parameters():
        param.requires_grad = ".lora." in name
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_lora(model: nn.Module, path: str):
    raw_model = getattr(model, "_orig_mod", model)
    if hasattr(raw_model, "module"):
        raw_model = raw_model.module
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, "lora"):
            for k, v in module.lora.state_dict().items():
                state_dict[f"{name}.lora.{k}"] = v.detach().cpu().half() if k.endswith(".weight") else v.detach().cpu()
    torch.save(state_dict, path)


def load_lora(model: nn.Module, path: str):
    device = next(model.parameters()).device
    state_dict = torch.load(path, map_location=device, weights_only=True)
    state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}
    for name, module in model.named_modules():
        if hasattr(module, "lora"):
            prefix = f"{name}.lora."
            lora_state = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
            if lora_state:
                module.lora.load_state_dict(lora_state, strict=False)


@torch.no_grad()
def merge_adapter_weights(model: nn.Module, path):
    """Merge a save_lora adapter into a fresh base model in memory for inference or export."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    groups = {}
    for name, tensor in state.items():
        layer, delimiter, key = name.removeprefix("module.").partition(".lora.")
        if not delimiter:
            raise ValueError(f"Not a LoRA adapter: {name}")
        groups.setdefault(layer, {})[key] = tensor
    if not groups:
        raise ValueError("Empty LoRA adapter")
    for name, weights in groups.items():
        module = model.get_submodule(name)
        if (not isinstance(module, nn.Linear) or hasattr(module, "lora") or name.endswith("lm_head")
                or set(weights) != {"A.weight", "B.weight", "scaling"}):
            raise ValueError(f"Invalid LoRA target or weights: {name}")
        a, b = weights["A.weight"], weights["B.weight"]
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                or (b.shape[0], a.shape[1]) != module.weight.shape):
            raise ValueError(f"Incompatible LoRA dimensions for {name}")
        module.weight.addmm_(b.to(module.weight), a.to(module.weight), alpha=weights["scaling"].item())


def merge_lora(model: nn.Module, lora_path: Optional[str], save_path: str):
    if lora_path:
        load_lora(model, lora_path)
    raw_model = getattr(model, "_orig_mod", model)
    if hasattr(raw_model, "module"):
        raw_model = raw_model.module
    state_dict = {k: v.detach().cpu().half() for k, v in raw_model.state_dict().items() if ".lora." not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and hasattr(module, "lora") and ".lora." not in name:
            base_w = module.weight.detach().float().cpu()
            delta = (
                module.lora.B.weight.detach().float().cpu() @ module.lora.A.weight.detach().float().cpu()
            ) * float(module.lora.scaling.item())
            state_dict[f"{name}.weight"] = (base_w + delta).half()
    torch.save(state_dict, save_path)
