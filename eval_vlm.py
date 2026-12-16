"""Local multimodal generation with a trained Jllama-Vision-928M checkpoint."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from dataset.encoding import prepare_turns, pack_tiles
from model.model_lora import merge_adapter_weights
from model.model_vlm import DynamicAnyResProcessor
from model.weights import ROOT, QWEN_DIR, config_for, initialize, load_tokenizer
from trainer.train import STAGES, pick_checkpoint


def resolve_checkpoint(path=None):
    if path:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return Path(path)
    outputs = {stage: ROOT / "out" / f"{spec[0]}_1024.pth" for stage, spec in STAGES.items()}
    available = [stage for stage, path in outputs.items() if path.is_file()]
    for stage in sorted(available, key=lambda s: outputs[s].stat().st_mtime_ns, reverse=True):
        try:
            return pick_checkpoint(ROOT / "out", stage)
        except ValueError as exc:
            import warnings
            warnings.warn(str(exc))
    if not available:
        for stage in reversed(STAGES):
            legacy = ROOT / "out" / f"{STAGES[stage][0]}_best_1024.pth"
            if legacy.is_file() and not outputs[stage].with_suffix(".selection.json").exists():
                return pick_checkpoint(ROOT / "out", stage)
    raise FileNotFoundError("No trained VLM in out/. Provide --checkpoint /path/to/vlm.pth")


def inference_args(parser):
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--qwen_dir", type=Path, default=QWEN_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--open_thinking", type=int, choices=(0, 1), default=0)
    parser.add_argument("--ocr", action="store_true")
    return parser


class Chat:
    def __init__(self, checkpoint=None, qwen_dir=QWEN_DIR, device="cpu", lora=None):
        self.tokenizer = load_tokenizer(qwen_dir)
        config = config_for(self.tokenizer, qwen_dir)
        self.device = device
        self.model = initialize(config, checkpoint=resolve_checkpoint(checkpoint))
        if lora:
            merge_adapter_weights(self.model, lora)
        if torch.device(device).type == "cuda":
            # Preserve the rotary frequency buffer in FP32.
            for p in self.model.parameters():
                p.data = p.data.bfloat16()
        self.model.to(device).eval()
        self.processor = DynamicAnyResProcessor()

    @torch.inference_mode()
    def answer(self, turns, images, max_new_tokens=256, max_seq_len=2048, thinking=False, ocr=False):
        if not 0 < max_new_tokens < max_seq_len <= self.model.config.max_position_embeddings:
            raise ValueError("Invalid sequence or generation limit")
        sequences, grids = prepare_turns(self.tokenizer, self.processor, [turns],
                                         [im.size for im in images], max_seq_len, ocr=ocr,
                                         generation=True, thinking=thinking, max_new_tokens=max_new_tokens)
        pixels, slots = pack_tiles(images, grids, self.processor)
        ids = torch.tensor(sequences, device=self.device)
        generated = self.model.generate(ids, pixel_values=pixels.to(self.device), tile_slots=slots.to(self.device),
                                        max_new_tokens=max_new_tokens, do_sample=False)
        answer_ids = generated[0, ids.shape[1]:].tolist()
        if answer_ids and answer_ids[-1] in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id):
            answer_ids.pop()
        return self.tokenizer.decode(answer_ids, skip_special_tokens=False).strip()


def main():
    p = inference_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--prompt")
    p.add_argument("--image", action="append", default=[])
    args = p.parse_args()
    chat = Chat(args.checkpoint, args.qwen_dir, args.device, args.lora)
    images = [Image.open(path).convert("RGB") for path in args.image]
    messages = []
    while True:
        try:
            question = args.prompt or input("用户（空行退出）> ").strip()
        except EOFError:
            break
        if not question:
            break
        if not messages and "<image>" not in question:
            question = "<image>\n" * len(images) + question
        messages.append(dict(role="user", content=question))
        answer = chat.answer(messages, images, args.max_new_tokens, args.max_seq_len, bool(args.open_thinking), args.ocr)
        print(answer)
        messages.append(dict(role="assistant", content=answer))
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
