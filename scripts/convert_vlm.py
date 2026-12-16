"""Export a complete local Hugging Face AutoModel directory with custom multimodal code."""
import argparse
from pathlib import Path
import shutil

from eval_vlm import resolve_checkpoint
from model.model_lora import merge_adapter_weights
from model.model_vlm import JllamaVisionConfig, JllamaVisionForConditionalGeneration
from model.weights import ROOT, QWEN_DIR, config_for, initialize, load_tokenizer


def export(model, tokenizer, dest):
    JllamaVisionConfig.register_for_auto_class()
    JllamaVisionForConditionalGeneration.register_for_auto_class("AutoModel")
    model.eval().save_pretrained(dest, safe_serialization=True)
    tokenizer.save_pretrained(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", type=Path, default=ROOT / "Jllama-Vision-928M")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--lora", type=Path)
    p.add_argument("--qwen_dir", type=Path, default=QWEN_DIR)
    args = p.parse_args()
    tok = load_tokenizer(args.qwen_dir)
    model = initialize(config_for(tok, args.qwen_dir), checkpoint=resolve_checkpoint(args.checkpoint))
    if args.lora:
        merge_adapter_weights(model, args.lora)
    export(model.bfloat16(), tok, args.output_dir)
    if (args.qwen_dir / "LICENSE").is_file():
        shutil.copyfile(args.qwen_dir / "LICENSE", args.output_dir / "LICENSE-Qwen3")
    print(f"Exported {args.output_dir}")


if __name__ == "__main__":
    main()
