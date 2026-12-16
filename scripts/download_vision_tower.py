"""Download pinned upstream snapshots and extract the SigLIP trunk, without a text tower or MAP head."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from model.model_vlm import JllamaVisionConfig, SiglipVisionTower
from model.weights import CACHE, VISION_FILE, config_for, load_tokenizer

SOURCES = {
    "Qwen/Qwen3-0.6B": ("c1899de289a04d12100db370d81485cdf75e47ca",
                       "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
    "google/siglip2-large-patch16-384": ("1b426889ea62b5a72bf9839009a1b184bfc9c178",
                                       "11bdb3cf00c4dc4f87e437c9c75087ca16fa21aea437b3576c103670ee3c73be"),
}


def fetch(repo, dest, offline):
    revision, expected = SOURCES[repo]
    files = ["config.json", "model.safetensors"]
    if repo.startswith("Qwen/"):
        files += ["tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
                  "generation_config.json", "LICENSE"]
    if not offline and not all((dest / name).exists() for name in files):
        snapshot_download(repo, local_dir=dest, revision=revision, allow_patterns=files)
    sha = hashlib.sha256()
    with (dest / "model.safetensors").open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {repo} at {dest}")
    print(f"{repo} verified {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=Path, default=CACHE)
    parser.add_argument("--out_path", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    root = args.cache_dir / "upstream"
    for repo in SOURCES:
        fetch(repo, root / repo.split("/")[-1], args.offline)
    qwen = root / "Qwen3-0.6B"
    config_for(load_tokenizer(qwen), qwen)
    with safe_open(root / "siglip2-large-patch16-384/model.safetensors", framework="pt") as tensors:
        sd = {k: tensors.get_tensor(k).bfloat16() for k in tensors.keys()
              if k.startswith("vision_model.") and not k.startswith("vision_model.head.")}
    with torch.device("meta"):
        tower = SiglipVisionTower(JllamaVisionConfig())
    tower.backbone.load_state_dict(sd, strict=True, assign=True)
    dest = args.out_path or args.cache_dir / "vision_tower" / VISION_FILE.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, str(dest) + ".tmp")
    os.replace(str(dest) + ".tmp", dest)
    print(f"Saved {sum(p.numel() for p in tower.parameters()):,} parameters to {dest}")


if __name__ == "__main__":
    main()
