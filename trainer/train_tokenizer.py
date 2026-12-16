"""Trains a custom Byte-Level BPE tokenizer (e.g. vocab_size=6400 or 16384) while strictly
preserving the exact special token IDs 0..35 (<|endoftext|>, <|im_start|>, <|im_end|>,
<|object_ref_*|>, <|box_*|>, <|vision_start|>, <|vision_end|>, <|image_pad|>, <tool_call>, <think>).
"""

import argparse
import json
import os
import shutil
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

RESERVED_TOKENS_0_TO_35 = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|buffer1|>",
    "<|buffer2|>",
    "<|buffer3|>",
    "<|buffer4|>",
    "<|buffer5|>",
    "<|buffer6|>",
    "<|buffer7|>",
    "<|buffer8|>",
    "<|buffer9|>",
]


def iter_corpus_texts(jsonl_path: str, max_bytes: int = 300 * 1024 * 1024) -> Iterable[str]:
    seen_bytes = 0
    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if seen_bytes >= max_bytes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "text" in obj:
                txt = str(obj["text"])
            elif "conversations" in obj:
                txt = "\n".join(str(m.get("content") or "") for m in obj["conversations"])
            else:
                continue
            seen_bytes += len(txt.encode("utf-8", errors="ignore"))
            yield txt


def train_bpe_tokenizer(corpus_jsonl: str, vocab_size: int, out_dir: str, template_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=RESERVED_TOKENS_0_TO_35,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(iter_corpus_texts(corpus_jsonl), trainer=trainer)

    # Verify IDs 0..35 match exact multimodal & chat protocol slots
    for expected_id, sym in enumerate(RESERVED_TOKENS_0_TO_35):
        actual_id = tok.token_to_id(sym)
        assert actual_id == expected_id, f"Special token {sym} got ID {actual_id}, expected {expected_id}"

    tok.save(os.path.join(out_dir, "tokenizer.json"))
    cfg_src = os.path.join(template_dir, "tokenizer_config.json")
    if os.path.exists(cfg_src) and os.path.abspath(cfg_src) != os.path.abspath(os.path.join(out_dir, "tokenizer_config.json")):
        shutil.copyfile(cfg_src, os.path.join(out_dir, "tokenizer_config.json"))
    print(f"[Tokenizer] Trained vocab_size={tok.get_vocab_size()} -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train Byte-Level BPE tokenizer for Jllama-Vision")
    parser.add_argument("--corpus_path", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--template_dir", type=str, default=os.path.join(ROOT, "model"))
    args = parser.parse_args()
    train_bpe_tokenizer(args.corpus_path, args.vocab_size, args.out_dir, args.template_dir)


if __name__ == "__main__":
    main()
