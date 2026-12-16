"""Builds Stage 0 pure-text datasets for training Jllama-498M (1280x24) from scratch:
  - Stage 0A-1: Token-packed uint16 binary blocks (seq_len=512, ~4.5B tokens)
  - Stage 0A-2: Long-context token-packed uint16 binary blocks (seq_len=1024 or 2048, progressive extension)
  - Stage 0B  : Multi-turn cleaned SFT JSONL (max_seq_len=2048) with precomputed `token_length`
                for 7-bucket dynamic padding + zero-leakage fixed validation set + C-Eval/CMMLU decontamination.

Note: Does NOT reuse any trained model weights. Raw open-source text corpora can be read via `--raw_text_dir`
(e.g. already downloaded open-source corpora on disk) or freshly downloaded into NVMe cache.
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from dataset.vlm_dataset import find_assistant_label_mask
from scripts.dedup_utils import extract_char_ngrams

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def stable_hash_unit(text: str, salt: str = "") -> float:
    h = hashlib.blake2b((salt + "\0" + text).encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(h, "little") / float(1 << 64)


class Uint16TokenPacker:
    def __init__(self, out_path: str, seq_len: int, bos_id: int, eos_id: int, max_blocks: int = 0):
        self.out_path = out_path
        self.tmp_path = out_path + ".part"
        self.seq_len = seq_len
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.max_blocks = max_blocks
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self._fh = open(self.tmp_path, "wb")
        self._buf: List[int] = []
        self.blocks_written = 0
        self.tokens_fed = 0

    def feed(self, token_ids: List[int]) -> bool:
        if not token_ids:
            return True
        if self.max_blocks > 0 and self.blocks_written >= self.max_blocks:
            return False
        wrapped = [self.bos_id] + token_ids + [self.eos_id]
        self.tokens_fed += len(wrapped)
        self._buf.extend(wrapped)
        while len(self._buf) >= self.seq_len:
            if self.max_blocks > 0 and self.blocks_written >= self.max_blocks:
                self._buf.clear()
                return False
            chunk = np.asarray(self._buf[: self.seq_len], dtype=np.uint16)
            self._fh.write(chunk.tobytes())
            del self._buf[: self.seq_len]
            self.blocks_written += 1
        return True

    def close(self) -> Dict[str, int]:
        self._fh.close()
        os.replace(self.tmp_path, self.out_path)
        return {
            "blocks": self.blocks_written,
            "packed_tokens": self.blocks_written * self.seq_len,
            "raw_tokens_fed": self.tokens_fed,
        }


def iter_raw_text_documents(source_path: str) -> Iterable[str]:
    if os.path.isfile(source_path) and source_path.endswith(".jsonl"):
        with open(source_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = str(obj.get("text") or obj.get("completion") or obj.get("content") or "").strip()
                    if len(txt) >= 32:
                        yield txt
                except Exception:
                    continue
    elif os.path.isdir(source_path):
        for pq_file in sorted(glob.glob(os.path.join(source_path, "**", "*.parquet"), recursive=True)):
            table = pq.read_table(pq_file)
            cols = table.column_names
            target_col = next((c for c in ("text", "content", "completion") if c in cols), None)
            if target_col is None:
                continue
            for val in table[target_col].to_pylist():
                txt = str(val or "").strip()
                if len(txt) >= 32:
                    yield txt
        for jl_file in sorted(glob.glob(os.path.join(source_path, "**", "*.jsonl"), recursive=True)):
            yield from iter_raw_text_documents(jl_file)


def load_holdout_text_ngrams(holdout_index_path: str) -> Set[bytes]:
    if not os.path.exists(holdout_index_path):
        return set()
    data = json.load(open(holdout_index_path, "r", encoding="utf-8"))
    return {bytes.fromhex(x) for x in data.get("text_13grams", [])}


def is_text_contaminated(text: str, holdout_ngrams: Set[bytes], hit_threshold: int = 3) -> bool:
    if not holdout_ngrams:
        return False
    grams = extract_char_ngrams(text, n=13)
    hits = sum(1 for g in grams if g in holdout_ngrams)
    return hits >= hit_threshold


def build_stage0a_packed(
    tokenizer,
    raw_dir: str,
    packed_dir: str,
    holdout_ngrams: Set[bytes],
    seq_len_p1: int = 512,
    seq_len_p2: int = 2048,
    min_long_doc_tokens: int = 768,
) -> Dict:
    sources = [
        ("pretrain_t2t", os.path.join(raw_dir, "pretrain_t2t.jsonl"), 1),
        ("wiki_cn", os.path.join(raw_dir, "extra", "wiki_cn"), 2),
        ("cci3_hq", os.path.join(raw_dir, "extra", "cci3_hq"), 1),
        ("zh_cosmopedia", os.path.join(raw_dir, "extra", "zh_cosmopedia"), 1),
        ("en_cosmopedia", os.path.join(raw_dir, "extra", "en_cosmopedia"), 1),
    ]
    p1_train = Uint16TokenPacker(
        os.path.join(packed_dir, f"pretrain_0a1_train_{seq_len_p1}.bin"),
        seq_len=seq_len_p1,
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
    )
    p1_val = Uint16TokenPacker(
        os.path.join(packed_dir, f"pretrain_0a1_val_{seq_len_p1}.bin"),
        seq_len=seq_len_p1,
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
    )
    p2_train = Uint16TokenPacker(
        os.path.join(packed_dir, f"pretrain_0a2_long_train_{seq_len_p2}.bin"),
        seq_len=seq_len_p2,
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
    )
    p2_val = Uint16TokenPacker(
        os.path.join(packed_dir, f"pretrain_0a2_long_val_{seq_len_p2}.bin"),
        seq_len=seq_len_p2,
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
    )

    report = {"sources": {}, "val_slices_0a1": {}, "contaminated_dropped": 0}
    for name, spath, repeat in sources:
        if not os.path.exists(spath):
            print(f"[Stage 0A] Skipping absent source {name} ({spath})")
            continue
        t0 = time.time()
        val_start = p1_val.blocks_written
        docs_train = 0
        docs_val = 0
        for doc in iter_raw_text_documents(spath):
            if is_text_contaminated(doc, holdout_ngrams):
                report["contaminated_dropped"] += 1
                continue
            ids = tokenizer(doc, add_special_tokens=False).input_ids
            if len(ids) < 16:
                continue
            is_val = stable_hash_unit(doc[:256], salt="jllama_0a") < 0.002 and (p1_val.blocks_written - val_start) < 1000
            if is_val:
                p1_val.feed(ids)
                if len(ids) >= min_long_doc_tokens and p2_val.blocks_written < 1000:
                    p2_val.feed(ids)
                docs_val += 1
            else:
                for _ in range(repeat):
                    p1_train.feed(ids)
                if len(ids) >= min_long_doc_tokens:
                    p2_train.feed(ids)
                docs_train += 1
        report["val_slices_0a1"][name] = [val_start, p1_val.blocks_written]
        report["sources"][name] = {
            "train_docs": docs_train,
            "val_docs": docs_val,
            "repeat": repeat,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    report["stage_0a1_train"] = p1_train.close()
    report["stage_0a1_val"] = p1_val.close()
    report["stage_0a2_long_train"] = p2_train.close()
    report["stage_0a2_long_val"] = p2_val.close()
    meta_path = os.path.join(packed_dir, "pretrain_val_meta.json")
    json.dump({"slices": report["val_slices_0a1"]}, open(meta_path, "w", encoding="utf-8"), indent=2)
    return report


def split_multiturn_conversation(
    convs: List[Dict], tokenizer, bos_id: List[int], eos_id: List[int], max_len: int
) -> List[Tuple[List[Dict], int, int]]:
    """Splits multi-turn pure-text dialogues exceeding max_len by atomic turn boundaries,
    returning [(sub_convs, total_token_len, supervised_token_len), ...].
    """
    sys_prefix = [convs[0]] if convs and convs[0].get("role") == "system" else []
    body = convs[len(sys_prefix) :]

    def _measure(msgs: List[Dict]) -> Tuple[int, int]:
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tokenizer(txt, add_special_tokens=False).input_ids
        if len(ids) > max_len:
            return len(ids), 0
        lbs = find_assistant_label_mask(ids, bos_id, eos_id, max_len)
        sup = sum(1 for x in lbs[1:] if x != -100)
        return len(ids), sup

    tot, sup = _measure(convs)
    if tot <= max_len and sup >= 4:
        return [(convs, tot, sup)]

    # Group into atomic user->(tool*)->assistant turns
    turns: List[List[Dict]] = []
    cur: List[Dict] = []
    for m in body:
        cur.append(m)
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            turns.append(cur)
            cur = []
    if cur:
        turns.append(cur)

    chunks: List[Tuple[List[Dict], int, int]] = []
    acc: List[Dict] = list(sys_prefix)
    for t in turns:
        cand = acc + t
        c_len, c_sup = _measure(cand)
        if c_len <= max_len:
            acc = cand
        else:
            if len(acc) > len(sys_prefix):
                a_len, a_sup = _measure(acc)
                if a_len <= max_len and a_sup >= 4:
                    chunks.append((acc, a_len, a_sup))
            single = list(sys_prefix) + t
            s_len, s_sup = _measure(single)
            if s_len <= max_len and s_sup >= 4:
                acc = single
            else:
                acc = list(sys_prefix)
    if len(acc) > len(sys_prefix):
        a_len, a_sup = _measure(acc)
        if a_len <= max_len and a_sup >= 4:
            chunks.append((acc, a_len, a_sup))
    return chunks


def build_stage0b_sft(
    tokenizer,
    raw_dir: str,
    out_dir: str,
    holdout_ngrams: Set[bytes],
    max_seq_len: int = 2048,
    max_val_samples: int = 3000,
) -> Dict:
    bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
    eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids

    sft_sources = [
        ("sft_t2t", os.path.join(raw_dir, "sft_t2t.jsonl"), 1),
        ("coig_cqia", os.path.join(raw_dir, "extra", "coig_cqia", "COIG-CQIA-full.jsonl"), 2),
    ]
    train_out = os.path.join(out_dir, "llm_sft_train.jsonl")
    val_out = os.path.join(out_dir, "val", "llm_sft_val.jsonl")
    os.makedirs(os.path.dirname(val_out), exist_ok=True)

    stats = {
        "max_seq_len": max_seq_len,
        "train_samples": 0,
        "val_samples": 0,
        "dropped_overlong_or_empty": 0,
        "contaminated_dropped": 0,
        "total_train_tokens": 0,
        "total_supervised_tokens": 0,
    }
    with open(train_out + ".part", "w", encoding="utf-8") as w_tr, open(val_out + ".part", "w", encoding="utf-8") as w_va:
        for sname, spath, repeat in sft_sources:
            if not os.path.exists(spath):
                print(f"[Stage 0B] Skipping absent SFT source {sname} ({spath})")
                continue
            with open(spath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    convs = rec.get("conversations")
                    if not convs or not isinstance(convs, list):
                        continue
                    first_q = next((str(m.get("content") or "") for m in convs if m.get("role") == "user"), "")
                    if not first_q:
                        continue
                    if is_text_contaminated(first_q, holdout_ngrams):
                        stats["contaminated_dropped"] += 1
                        continue

                    is_val = stable_hash_unit(first_q, salt="jllama_0b") < 0.002 and stats["val_samples"] < max_val_samples
                    sub_items = split_multiturn_conversation(convs, tokenizer, bos_id, eos_id, max_seq_len)
                    if not sub_items:
                        stats["dropped_overlong_or_empty"] += 1
                        continue
                    for sub_convs, tok_len, sup_len in sub_items:
                        row = json.dumps(
                            {"source": sname, "token_length": tok_len, "conversations": sub_convs},
                            ensure_ascii=False,
                        )
                        if is_val:
                            w_va.write(row + "\n")
                            stats["val_samples"] += 1
                        else:
                            for _ in range(repeat):
                                w_tr.write(row + "\n")
                                stats["train_samples"] += 1
                                stats["total_train_tokens"] += tok_len
                                stats["total_supervised_tokens"] += sup_len

    os.replace(train_out + ".part", train_out)
    os.replace(val_out + ".part", val_out)
    if stats["train_samples"] > 0:
        stats["mean_token_length"] = round(stats["total_train_tokens"] / stats["train_samples"], 1)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Build Stage 0 pure-text datasets for Jllama-498M")
    parser.add_argument("--tokenizer_dir", type=str, default=os.path.join(ROOT, "model"))
    parser.add_argument(
        "--raw_text_dir",
        type=str,
        default="/mnt/hdd/hzx/minimind/ZhiXingMind/dataset",
        help="Directory containing open-source raw text JSONL/Parquet corpora",
    )
    parser.add_argument("--out_dir", type=str, default=os.path.join(ROOT, "dataset"))
    parser.add_argument("--packed_dir", type=str, default=os.path.join(ROOT, "dataset", "packed"))
    parser.add_argument(
        "--holdout_index",
        type=str,
        default=os.path.join(ROOT, "dataset", "benchmark_holdout", "holdout_index.json"),
    )
    parser.add_argument("--stages", nargs="+", default=["0a", "0b"], choices=["0a", "0b"])
    parser.add_argument("--seq_len_0a1", type=int, default=512)
    parser.add_argument("--seq_len_0a2", type=int, default=2048)
    parser.add_argument("--seq_len_0b", type=int, default=2048)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    assert tokenizer.vocab_size <= 65535, "uint16 packing requires vocab_size <= 65535"
    holdout_ngrams = load_holdout_text_ngrams(args.holdout_index)

    report_path = os.path.join(args.out_dir, "val", "stage0_build_report.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    report = json.load(open(report_path, "r", encoding="utf-8")) if os.path.exists(report_path) else {}
    report["vocab_size"] = tokenizer.vocab_size

    if "0a" in args.stages:
        report["stage_0a"] = build_stage0a_packed(
            tokenizer,
            raw_dir=args.raw_text_dir,
            packed_dir=args.packed_dir,
            holdout_ngrams=holdout_ngrams,
            seq_len_p1=args.seq_len_0a1,
            seq_len_p2=args.seq_len_0a2,
        )
    if "0b" in args.stages:
        report["stage_0b"] = build_stage0b_sft(
            tokenizer,
            raw_dir=args.raw_text_dir,
            out_dir=args.out_dir,
            holdout_ngrams=holdout_ngrams,
            max_seq_len=args.seq_len_0b,
        )

    json.dump(report, open(report_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[Stage 0 Data Build Complete] Report -> {report_path}")


if __name__ == "__main__":
    main()
