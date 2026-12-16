import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import PreTrainedModel, SiglipVisionConfig, SiglipVisionModel

from dataclasses import dataclass
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm as RMSNorm


@dataclass
class JllamaCausalLMOutput(CausalLMOutputWithPast):
    loss_sum: Optional[torch.Tensor] = None
    valid_tokens: Optional[torch.Tensor] = None
    token_logps: Optional[torch.Tensor] = None


class JllamaVisionConfig(Qwen3Config):
    model_type = "jllama_vision"

    def __init__(
        self,
        vision_model_name: str = "google/siglip2-large-patch16-384",
        vision_hidden_size: int = 1024,
        vision_intermediate_size: int = 4096,
        vision_num_layers: int = 24,
        vision_num_heads: int = 16,
        vision_image_size: int = 384,
        vision_patch_size: int = 16,
        vision_mid_layer: int = 16,
        pixel_unshuffle_scale: int = 2,
        projector_intermediate_size: int = 3072,
        num_tile_slots: int = 10,
        vision_bos_token_id: int = 151652,
        vision_eos_token_id: int = 151653,
        image_token_id: int = 151655,
        max_tiles_per_image: int = 5,
        max_tiles_per_sample: int = 6,
        max_tiles_per_microbatch: int = 12,
        vis_hard_cap: int = 1024,
        gen_reserve_tokens: int = 512,
        use_dual_layer_fusion: bool = True,
        **kwargs,
    ):
        defaults = dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                        num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                        vocab_size=151936, rope_theta=1e6, max_position_embeddings=40960,
                        tie_word_embeddings=True, bos_token_id=151643, eos_token_id=151645,
                        pad_token_id=151643)
        super().__init__(**{**defaults, **kwargs})
        self.vision_model_name = vision_model_name
        self.vision_hidden_size = vision_hidden_size
        self.vision_intermediate_size = vision_intermediate_size
        self.vision_num_layers = vision_num_layers
        self.vision_num_heads = vision_num_heads
        self.vision_image_size = vision_image_size
        self.vision_patch_size = vision_patch_size
        self.vision_mid_layer = vision_mid_layer
        self.pixel_unshuffle_scale = pixel_unshuffle_scale
        self.projector_intermediate_size = projector_intermediate_size
        self.num_tile_slots = num_tile_slots
        self.vision_bos_token_id = vision_bos_token_id
        self.vision_eos_token_id = vision_eos_token_id
        self.image_token_id = image_token_id
        self.max_tiles_per_image = max_tiles_per_image
        self.max_tiles_per_sample = max_tiles_per_sample
        self.max_tiles_per_microbatch = max_tiles_per_microbatch
        self.vis_hard_cap = vis_hard_cap
        self.gen_reserve_tokens = gen_reserve_tokens
        self.use_dual_layer_fusion = use_dual_layer_fusion

        grid = self.vision_image_size // self.vision_patch_size
        if grid % self.pixel_unshuffle_scale != 0:
            raise ValueError(
                f"Patch grid {grid} must be divisible by pixel_unshuffle_scale {self.pixel_unshuffle_scale}."
            )
        self.raw_patch_grid = grid
        self.tokens_per_tile = (grid // self.pixel_unshuffle_scale) ** 2


class DynamicAnyResProcessor:
    """Aspect-ratio & prompt-budget aware image tiler (fixes P0-6, P0-7, P0-8).

    Tile slot semantics (10 slots):
      0      : 1x1 global full image (384x384 letterbox)
      1, 2   : 1x2 horizontal left / right crops (from 384x768 canvas)
      3, 4   : 2x1 vertical top / bottom crops (from 768x384 canvas)
      5..8   : 2x2 high-res quadrants TL, TR, BL, BR (from 768x768 canvas)
      9      : auxiliary fallback / multi-image slot
    """

    TILE_SLOTS_MAP: Dict[Tuple[int, int], List[int]] = {
        (1, 1): [0],
        (1, 2): [0, 1, 2],
        (2, 1): [0, 3, 4],
        (2, 2): [0, 5, 6, 7, 8],
    }

    def __init__(
        self,
        image_size: int = 384,
        tokens_per_tile: int = 144,
        max_tiles_per_image: int = 5,
        max_tiles_per_sample: int = 6,
        vis_hard_cap: int = 1024,
        gen_reserve_tokens: int = 512,
    ):
        self.image_size = image_size
        self.tokens_per_tile = tokens_per_tile
        self.max_tiles_per_image = max_tiles_per_image
        self.max_tiles_per_sample = max_tiles_per_sample
        self.vis_hard_cap = vis_hard_cap
        self.gen_reserve_tokens = gen_reserve_tokens

    def tokens_for_k(self, k_tiles: int) -> int:
        """Total token span including <|vision_start|> and <|vision_end|>."""
        return k_tiles * self.tokens_per_tile + 2

    def compute_visual_budget(
        self,
        prompt_token_len: int,
        max_seq_len: int = 2048,
        gen_reserve: Optional[int] = None,
        vis_hard_cap: Optional[int] = None,
    ) -> int:
        """Initial prompt-only budget. The caller also checks the longest actual response.
        """
        reserve = self.gen_reserve_tokens if gen_reserve is None else gen_reserve
        cap = self.vis_hard_cap if vis_hard_cap is None else vis_hard_cap
        return max(self.tokens_for_k(1), min(cap, max_seq_len - prompt_token_len - reserve))

    def select_single_grid(
        self,
        width: int,
        height: int,
        is_ocr_or_chart: bool = False,
        force_single_tile: bool = False,
    ) -> Tuple[int, int]:
        """Gap-free mutually exclusive resolution & aspect-ratio router (P0-6)."""
        if force_single_tile or self.max_tiles_per_image <= 1 or width <= 0 or height <= 0:
            return (1, 1)
        max_edge = max(width, height)
        min_edge = min(width, height)
        aspect = max_edge / max(1.0, float(min_edge))

        if aspect >= 1.6 and max_edge > 512 and self.max_tiles_per_image >= 3:
            return (1, 2) if width >= height else (2, 1)
        elif (min_edge > 512 or (is_ocr_or_chart and max_edge >= 448)) and self.max_tiles_per_image >= 5:
            return (2, 2)
        else:
            return (1, 1)

    def plan_sample_grids(
        self,
        image_sizes: Sequence[Tuple[int, int]],
        prompt_token_len: int,
        max_seq_len: int = 2048,
        is_ocr_or_chart: bool = False,
        force_single_tile: bool = False,
        required_answer_len: int = 0,
    ) -> List[Tuple[int, int]]:
        """Allocates grids for M>=0 images under both visual token budget and max_tiles_per_sample."""
        num_imgs = len(image_sizes)
        if num_imgs == 0:
            return []
        minimum = num_imgs * self.tokens_for_k(1)
        if (num_imgs > self.max_tiles_per_sample or minimum > self.vis_hard_cap
                or minimum + prompt_token_len + required_answer_len > max_seq_len):
            raise ValueError("Image count or minimum visual token budget exceeds the configured limit")
        if force_single_tile or num_imgs >= 3:
            return [(1, 1)] * num_imgs

        vis_budget = self.compute_visual_budget(prompt_token_len, max_seq_len=max_seq_len)
        if required_answer_len > 0:
            # Offline safeguard for DPO/SFT if max(L_chosen, L_rejected) exceeds gen_reserve
            strict_cap = max_seq_len - prompt_token_len - required_answer_len - 16
            vis_budget = min(vis_budget, max(self.tokens_for_k(1) * num_imgs, strict_cap))

        grids = [
            self.select_single_grid(w, h, is_ocr_or_chart=is_ocr_or_chart, force_single_tile=False)
            for (w, h) in image_sizes
        ]

        def _total_tiles(gs: List[Tuple[int, int]]) -> int:
            return sum(len(self.TILE_SLOTS_MAP[g]) for g in gs)

        def _total_tokens(gs: List[Tuple[int, int]]) -> int:
            return sum(self.tokens_for_k(len(self.TILE_SLOTS_MAP[g])) for g in gs)

        # Downgrade lowest-area images step-by-step (5 -> 3 -> 1) until within budget & tile limit
        areas = [w * h for (w, h) in image_sizes]
        order = sorted(range(num_imgs), key=lambda idx: areas[idx])
        while _total_tiles(grids) > self.max_tiles_per_sample or _total_tokens(grids) > vis_budget:
            changed = False
            for idx in order:
                g = grids[idx]
                if g == (2, 2):
                    w, h = image_sizes[idx]
                    grids[idx] = (1, 2) if w >= h else (2, 1)
                    changed = True
                    break
                elif g in ((1, 2), (2, 1)):
                    grids[idx] = (1, 1)
                    changed = True
                    break
            if not changed:
                break
        return grids

    def _letterbox_to_canvas(self, img: Image.Image, target_h: int, target_w: int) -> Image.Image:
        img = img.convert("RGB")
        orig_w, orig_h = img.size
        scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = img.resize((new_w, new_h), resample=Image.BICUBIC)
        canvas = Image.new("RGB", (target_w, target_h), color=(128, 128, 128))
        off_x = (target_w - new_w) // 2
        off_y = (target_h - new_h) // 2
        canvas.paste(resized, (off_x, off_y))
        return canvas

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5  # SigLIP [-1, 1] normalization
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def process_image_with_grid(
        self, img: Image.Image, grid: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.LongTensor]:
        """Returns pixel_values (K, 3, S, S) and tile_slots (K,)."""
        S = self.image_size
        global_tile = self._pil_to_tensor(self._letterbox_to_canvas(img, S, S))
        if grid == (1, 1):
            return global_tile.unsqueeze(0), torch.tensor([0], dtype=torch.long)

        gh, gw = grid
        canvas = self._letterbox_to_canvas(img, gh * S, gw * S)
        tiles = [global_tile]
        for r in range(gh):
            for c in range(gw):
                crop = canvas.crop((c * S, r * S, (c + 1) * S, (r + 1) * S))
                tiles.append(self._pil_to_tensor(crop))
        slots = torch.tensor(self.TILE_SLOTS_MAP[grid], dtype=torch.long)
        return torch.stack(tiles, dim=0), slots

    @staticmethod
    def encode_box_1000(box_xyxy: Sequence[float], orig_w: int, orig_h: int) -> List[int]:
        x1, y1, x2, y2 = box_xyxy
        return [
            max(0, min(1000, int(round(x1 / max(1, orig_w) * 1000)))),
            max(0, min(1000, int(round(y1 / max(1, orig_h) * 1000)))),
            max(0, min(1000, int(round(x2 / max(1, orig_w) * 1000)))),
            max(0, min(1000, int(round(y2 / max(1, orig_h) * 1000)))),
        ]

    @staticmethod
    def decode_box_1000(norm_xyxy: Sequence[float], orig_w: int, orig_h: int) -> List[float]:
        nx1, ny1, nx2, ny2 = norm_xyxy
        return [
            nx1 * orig_w / 1000.0,
            ny1 * orig_h / 1000.0,
            nx2 * orig_w / 1000.0,
            ny2 * orig_h / 1000.0,
        ]


class SiglipVisionTower(nn.Module):
    """Pure SigLIP2-Large-Patch16-384 vision tower (exact 303,688,704 params, no pooling head)."""

    def __init__(self, config: JllamaVisionConfig):
        super().__init__()
        self.config = config
        vit_cfg = SiglipVisionConfig(
            hidden_size=config.vision_hidden_size,
            intermediate_size=config.vision_intermediate_size,
            num_hidden_layers=config.vision_num_layers,
            num_attention_heads=config.vision_num_heads,
            image_size=config.vision_image_size,
            patch_size=config.vision_patch_size,
            vision_use_head=False,
        )
        self.backbone = SiglipVisionModel(vit_cfg)
        self.mid_layer = config.vision_mid_layer

    def set_trainable_layers(self, unfreeze_top_k: int = 0):
        """Progressive unfreezing controller:
          0  : completely frozen (Stage 1 / Stage 2A / Stage 3)
          k>0: unfreeze last k encoder layers + post_layernorm (Stage 2B: k=6)
          >=L: full vision tower unfrozen (Stage 2C)
        """
        total_layers = self.config.vision_num_layers
        if unfreeze_top_k <= 0:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
            return
        if unfreeze_top_k >= total_layers:
            self.backbone.requires_grad_(True)
            return

        self.backbone.requires_grad_(False)
        start_idx = total_layers - unfreeze_top_k
        for idx in range(start_idx, total_layers):
            self.backbone.vision_model.encoder.layers[idx].requires_grad_(True)
        self.backbone.vision_model.post_layernorm.requires_grad_(True)

    def has_trainable_params(self) -> bool:
        return any(p.requires_grad for p in self.backbone.parameters())

    def gradient_checkpointing_enable(self):
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def gradient_checkpointing_disable(self):
        self.backbone.gradient_checkpointing_disable()

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        need_grad = self.training and self.has_trainable_params()
        if not need_grad:
            with torch.no_grad():
                outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
                return outputs.hidden_states[self.mid_layer], outputs.last_hidden_state
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        return outputs.hidden_states[self.mid_layer], outputs.last_hidden_state


class SwiGLUMultiModalProjector(nn.Module):
    """L16+L24 Gated Fusion + 2x2 PixelUnshuffle + SwiGLU(4096->3072->1024) + 2D/Tile PosEmbed
    Exact parameter count: 28,475,392 (28.48M).
    """

    def __init__(self, config: JllamaVisionConfig):
        super().__init__()
        self.config = config
        self.vis_dim = config.vision_hidden_size
        self.scale = config.pixel_unshuffle_scale
        self.grid = config.raw_patch_grid
        self.folded_grid = self.grid // self.scale
        self.folded_dim = self.vis_dim * (self.scale ** 2)
        self.use_dual_layer_fusion = config.use_dual_layer_fusion

        self.mid_norm = RMSNorm(self.vis_dim, eps=config.rms_norm_eps)
        self.mid_gate = nn.Parameter(torch.full((self.vis_dim,), 0.1 if self.use_dual_layer_fusion else 0.0))
        if not self.use_dual_layer_fusion:
            self.mid_norm.requires_grad_(False)
            self.mid_gate.requires_grad_(False)

        self.in_norm = RMSNorm(self.folded_dim, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(self.folded_dim, config.projector_intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.folded_dim, config.projector_intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.projector_intermediate_size, config.hidden_size, bias=False)

        self.grid_2d_pos = nn.Embedding(config.tokens_per_tile, config.hidden_size)
        self.tile_pos = nn.Embedding(config.num_tile_slots, config.hidden_size)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.mid_norm.weight)
        nn.init.constant_(self.mid_gate, 0.1 if self.use_dual_layer_fusion else 0.0)
        nn.init.ones_(self.in_norm.weight)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0))
        nn.init.normal_(self.grid_2d_pos.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.tile_pos.weight, mean=0.0, std=0.01)

    def pixel_unshuffle_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Reversible 2x2 Space-to-Depth folding: (N, G*G, C) -> (N, (G/s)^2, C * s^2)."""
        n, _, c = x.shape
        g = self.grid
        s = self.scale
        fg = self.folded_grid
        x = x.view(n, g, g, c).view(n, fg, s, fg, s, c)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(n, fg * fg, c * s * s)

    def forward(
        self,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        tile_slots: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        if self.use_dual_layer_fusion:
            gate = self.mid_gate.to(h_final.dtype)
            h_fused = h_final + gate * self.mid_norm(h_mid)
        else:
            h_fused = h_final

        x = self.pixel_unshuffle_2d(h_fused)
        x = self.in_norm(x)
        x = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        pos_2d = self.grid_2d_pos.weight.unsqueeze(0).to(x.dtype)
        if tile_slots is None:
            tile_slots = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pos_tile = self.tile_pos(tile_slots).unsqueeze(1).to(x.dtype)
        return x + pos_2d + pos_tile

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def calibrate_to_text_l2_norm(
        self,
        text_embedding_weight: torch.Tensor,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        tile_slots: Optional[torch.LongTensor] = None,
        text_vocab_size: int = 151643,
    ) -> Dict[str, float]:
        """Calibrates down_proj so initial visual token vector L2 norm matches text token vector L2 norm.
        Fixes P0-4: strictly uses per-token vector L2 norm (norm(dim=-1).mean()) on both sides
        (eliminating the sqrt(d)=35.78x RMS mismatch) and verifies post-position-embedding L2 norm.
        """
        # Do not reuse stale/no-grad autocast weights across the in-place rescaling.
        h_mid = h_mid.to(self.down_proj.weight.dtype)
        h_final = h_final.to(self.down_proj.weight.dtype)
        emb_slice = text_embedding_weight[:text_vocab_size]
        target_text_l2 = float(emb_slice.float().norm(p=2, dim=-1).mean().item())

        if self.use_dual_layer_fusion:
            h_fused = h_final + self.mid_gate.to(h_final.dtype) * self.mid_norm(h_mid)
        else:
            h_fused = h_final
        x = self.in_norm(self.pixel_unshuffle_2d(h_fused))
        mlp_out = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        pos_2d = self.grid_2d_pos.weight.unsqueeze(0).float()
        if tile_slots is None:
            tile_slots = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pos_tile = self.tile_pos(tile_slots).unsqueeze(1).float()
        pos_sum = pos_2d + pos_tile
        pos_norm_sq = float(pos_sum.pow(2).sum(dim=-1).mean().item())

        before_total_l2 = float((mlp_out.float() + pos_sum).norm(p=2, dim=-1).mean().item())
        mlp_raw_l2 = float(mlp_out.float().norm(p=2, dim=-1).mean().item())
        desired_mlp_l2 = math.sqrt(max(target_text_l2 ** 2 - pos_norm_sq, (0.5 * target_text_l2) ** 2))
        scale = desired_mlp_l2 / max(mlp_raw_l2, 1e-8)
        self.down_proj.weight.mul_(scale)

        after_out = self.forward(h_mid, h_final, tile_slots=tile_slots)
        after_total_l2 = float(after_out.float().norm(p=2, dim=-1).mean().item())
        return {
            "target_text_l2": target_text_l2,
            "before_vis_l2": before_total_l2,
            "after_vis_l2": after_total_l2,
            "applied_scale": scale,
        }


class JllamaVisionForConditionalGeneration(PreTrainedModel):
    """Jllama-Vision-928M, with Qwen3 and a headless SigLIP2 vision encoder."""

    _supports_sdpa = True

    config_class = JllamaVisionConfig
    supports_gradient_checkpointing = True
    _tied_weights_keys = ["llm.lm_head.weight"]

    def __init__(
        self,
        config: Optional[JllamaVisionConfig] = None,
        vision_tower: Optional[SiglipVisionTower] = None,
        language_model: Optional[Qwen3ForCausalLM] = None,
    ):
        self.config = config or JllamaVisionConfig()
        super().__init__(self.config)
        self.vision_tower = vision_tower if vision_tower is not None else SiglipVisionTower(self.config)
        self.vision_proj = SwiGLUMultiModalProjector(self.config)
        self.llm = language_model if language_model is not None else Qwen3ForCausalLM(self.config)

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def configure_stage(self, stage: str, grad_checkpoint=True):
        if stage not in ("1", "2a", "2b", "2c", "3"):
            raise ValueError(f"Unknown stage {stage}")
        self.gradient_checkpointing_disable()
        self.llm.requires_grad_(stage != "1")
        self.vision_proj.requires_grad_(True)
        if not self.config.use_dual_layer_fusion:
            self.vision_proj.mid_gate.requires_grad_(False)
            self.vision_proj.mid_norm.requires_grad_(False)
        layers = {"2b": 6, "2c": self.config.vision_num_layers}.get(stage, 0)
        self.vision_tower.set_trainable_layers(layers)
        if grad_checkpoint:
            self.gradient_checkpointing_enable(vit=layers > 0, llm=True)
        return self.train()

    def train(self, mode=True):
        super().train(mode)
        if not self.vision_tower.has_trainable_params():
            self.vision_tower.eval()
        return self

    def tie_weights(self):
        if self.config.tie_word_embeddings:
            self.llm.tie_weights()

    def share_vision_tower_from(self, other_vlm: "JllamaVisionForConditionalGeneration"):
        """Shares a single frozen VisionTower reference in VRAM (Stage 3 VLM-DPO optimization)."""
        self.vision_tower = other_vlm.vision_tower

    def gradient_checkpointing_enable(self, vit: bool = True, llm: bool = True):
        if vit:
            self.vision_tower.gradient_checkpointing_enable()
        if llm:
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def gradient_checkpointing_disable(self):
        self.vision_tower.gradient_checkpointing_disable()
        self.llm.gradient_checkpointing_disable()

    def extract_vision_features(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.vision_tower(pixel_values)

    def project_vision_features(
        self,
        vision_outputs: Tuple[torch.Tensor, torch.Tensor],
        tile_slots: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        h_mid, h_final = vision_outputs
        z_vis = self.vision_proj(h_mid, h_final, tile_slots=tile_slots)
        return z_vis.reshape(-1, z_vis.size(-1))

    def build_multimodal_inputs_embeds(
        self,
        input_ids: torch.LongTensor,
        pixel_values: Optional[torch.Tensor] = None,
        tile_slots: Optional[torch.LongTensor] = None,
        precomputed_vision_outputs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        image_token_count: Optional[int] = None,
    ) -> torch.Tensor:
        inputs_embeds = self.llm.model.embed_tokens(input_ids)

        has_images = (
            precomputed_vision_outputs is not None
            or (pixel_values is not None and pixel_values.numel() > 0 and pixel_values.size(0) > 0)
        )
        image_mask = input_ids == self.config.image_token_id
        # The trainer counts the actual placeholders on CPU before transferring IDs.
        num_img_placeholders = int(image_mask.sum()) if image_token_count is None else image_token_count

        if not has_images or num_img_placeholders == 0:
            if num_img_placeholders != 0:
                raise ValueError(
                    f"input_ids contains {num_img_placeholders} <|image_pad|> tokens, "
                    "but no pixel_values / precomputed_vision_outputs were provided."
                )
            if has_images:
                raise ValueError("Images supplied without matching visual placeholders")
            return inputs_embeds

        if precomputed_vision_outputs is None:
            vision_outputs = self.extract_vision_features(pixel_values)
        else:
            vision_outputs = precomputed_vision_outputs

        vis_embeds = self.project_vision_features(vision_outputs, tile_slots=tile_slots)
        if vis_embeds.size(0) != num_img_placeholders:
            raise ValueError(
                f"Visual token count mismatch: projected {vis_embeds.size(0)} tokens "
                f"vs {num_img_placeholders} <|image_pad|> placeholders in input_ids."
            )

        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask.unsqueeze(-1), vis_embeds.to(dtype=inputs_embeds.dtype)
        )
        return inputs_embeds

    def _token_logps(self, hidden, labels, chunk_size):
        """Only project supervised positions. Recompute CE in backward to bound vocabulary memory."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        targets = labels[:, 1:]
        valid = targets.ne(-100)
        x, y = hidden[:, :-1][valid], targets[valid]
        if not y.numel():
            raise ValueError("Empty assistant supervision")

        def log_probs(features, target):
            scores = self.llm.lm_head(features)
            return -F.cross_entropy(scores.float(), target, reduction="none")

        chunks = []
        for features, target in zip(x.split(chunk_size), y.split(chunk_size)):
            if torch.is_grad_enabled():
                logps = checkpoint(log_probs, features, target, use_reentrant=False)
            else:
                logps = log_probs(features, target)
            chunks.append(logps)
        return hidden.new_zeros(targets.shape, dtype=torch.float32).masked_scatter(valid, torch.cat(chunks))

    def forward(self, input_ids, pixel_values=None, tile_slots=None, precomputed_vision_outputs=None,
                attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0,
                labels=None, loss_reduction="mean", chunk_size=128, image_token_count=None, **kwargs):
        prefilling = past_key_values is None or past_key_values.get_seq_length() == 0
        if prefilling:
            inputs = self.build_multimodal_inputs_embeds(input_ids, pixel_values, tile_slots,
                                                         precomputed_vision_outputs, image_token_count)
        else:
            inputs = self.get_input_embeddings()(input_ids)
        if labels is None:
            return self.llm(inputs_embeds=inputs, attention_mask=attention_mask, use_cache=use_cache,
                            past_key_values=past_key_values, logits_to_keep=logits_to_keep, **kwargs)
        if loss_reduction not in ("mean", "sum"):
            raise ValueError("loss_reduction must be mean or sum")
        hidden = self.llm.model(inputs_embeds=inputs, attention_mask=attention_mask,
                                use_cache=False, return_dict=True).last_hidden_state
        logps = self._token_logps(hidden, labels, chunk_size)
        total = -logps.sum()
        count = labels[:, 1:].ne(-100).sum()
        return JllamaCausalLMOutput(loss=total if loss_reduction == "sum" else total / count,
                                    loss_sum=total, valid_tokens=count, token_logps=logps)

    @torch.inference_mode()
    def generate(self, input_ids, pixel_values=None, tile_slots=None, attention_mask=None,
                 max_new_tokens=256, do_sample=False, **kwargs):
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id).long()
        if attention_mask.shape != input_ids.shape or input_ids.ndim != 2:
            raise ValueError("Expected input_ids and attention_mask with matching [batch, length] shapes")
        original_ids = input_ids
        # Decoder-only generation reads the final position. Compact valid tokens to
        # the right without changing image order, then restore the caller's prefix.
        if not attention_mask[:, -1].all():
            if not attention_mask.any(dim=1).all():
                raise ValueError("Cannot generate from an entirely padded prompt")
            order = attention_mask.long().argsort(dim=1, stable=True)
            input_ids = input_ids.gather(1, order)
            attention_mask = attention_mask.gather(1, order)
        if not do_sample:
            for name in ("temperature", "top_p", "top_k"):
                kwargs.setdefault(name, None)
        kwargs.setdefault("pad_token_id", self.config.pad_token_id)
        kwargs.setdefault("eos_token_id", [self.config.eos_token_id, self.config.pad_token_id])
        # HF maintains the original token IDs for the returned prefix and uses embeddings only on prefill.
        embeds = self.build_multimodal_inputs_embeds(input_ids, pixel_values, tile_slots)
        result = self.llm.generate(input_ids=input_ids, inputs_embeds=embeds, attention_mask=attention_mask,
                                   max_new_tokens=max_new_tokens, do_sample=do_sample, **kwargs)
        if input_ids is not original_ids:
            sequences = result if torch.is_tensor(result) else result.sequences
            repeats = sequences.size(0) // original_ids.size(0)
            sequences[:, :original_ids.size(1)] = original_ids.repeat_interleave(repeats, dim=0)
        return result
