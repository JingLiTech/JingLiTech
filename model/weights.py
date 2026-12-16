"""Checked, offline loading for the two towers and full stage checkpoints."""
import os
from pathlib import Path

import torch
from transformers.modeling_utils import no_init_weights
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from .model_vlm import JllamaVisionConfig, JllamaVisionForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.getenv("JLLAMA_CACHE", "/mnt/nvme0/hzx_jllama_vision_cache"))
QWEN_DIR = CACHE / "upstream/Qwen3-0.6B"
VISION_FILE = CACHE / "vision_tower/siglip2_large_384.pth"
IM_TOKENS = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>")


def load_tokenizer(path=QWEN_DIR):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    for token in (*IM_TOKENS, "<|im_start|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(token)
        if tid is None or tok.encode(token, add_special_tokens=False) != [tid]:
            raise ValueError(f"Missing Qwen special token {token} in {path}")
    if tok.pad_token_id is None or not tok.chat_template or tok.eos_token != "<|im_end|>":
        raise ValueError("Qwen3 tokenizer with native chat template required")
    return tok


def config_for(tokenizer, qwen_dir=QWEN_DIR):
    q = Qwen3Config.from_pretrained(qwen_dir, local_files_only=True)
    c = JllamaVisionConfig()
    for key in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "intermediate_size", "tie_word_embeddings",
                "rope_theta", "rms_norm_eps", "max_position_embeddings", "eos_token_id", "bos_token_id"):
        if getattr(c, key) != getattr(q, key):
            raise ValueError(f"Expected Qwen3-0.6B {key}={getattr(c,key)}, got {getattr(q,key)}")
    ids = tokenizer.convert_tokens_to_ids(list(IM_TOKENS))
    if ids != [c.vision_bos_token_id, c.vision_eos_token_id, c.image_token_id] or (
        tokenizer.pad_token_id != c.pad_token_id or tokenizer.eos_token_id != c.eos_token_id
        or len(tokenizer) > c.vocab_size
    ):
        raise ValueError("Tokenizer IDs incompatible with Qwen3-0.6B. Do not use the legacy 6400 tokenizer.")
    return c


def read_weights(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing required weights: {path}")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def initialize(config, qwen_dir=QWEN_DIR, vision_file=VISION_FILE, checkpoint=None):
    """Stage 1 requires both official sources. Subsequent stages require a full VLM."""
    if checkpoint:
        sd = read_weights(checkpoint)
        with no_init_weights():
            model = JllamaVisionForConditionalGeneration(config)
        model.load_state_dict(sd, strict=True)
    else:
        vision = read_weights(vision_file)
        llm, info = Qwen3ForCausalLM.from_pretrained(
            qwen_dir, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            attn_implementation="sdpa", output_loading_info=True,
        )
        if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete Qwen3 weights: {info}")
        model = JllamaVisionForConditionalGeneration(config, language_model=llm)
        model.vision_tower.backbone.load_state_dict(vision, strict=True)
    model.tie_weights()
    return model
