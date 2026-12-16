"""Pre-builds the global benchmark decontamination index (dataset/benchmark_holdout/holdout_index.json)
BEFORE constructing Stage 0~3 training sets.

Covers:
  - Visual benchmarks (3-level fingerprints: Canonical ID + SHA256/RGB64 + 64-bit dHash):
      MMBench-CN, OCRBench, ChartQA (test), DocVQA (val), RefCOCO (val/test), POPE, MathVista (testmini)
  - Text benchmarks (13-gram hashes):
      C-Eval (val), CMMLU (test/dev)
"""

import argparse
import glob
import io
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image

from scripts.dedup_utils import (
    compute_bytes_sha256,
    compute_dhash64,
    compute_normalized_rgb_hash,
    extract_canonical_image_id,
    extract_char_ngrams,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_HOLDOUT_DIR = os.path.join(ROOT, "dataset", "benchmark_holdout")


def fingerprint_pil_image(img: Image.Image, raw_bytes: bytes = b"", name_hint: str = "", bench_name: str = "") -> dict:
    return {
        "benchmark": bench_name,
        "canonical_id": extract_canonical_image_id(name_hint, dataset_hint=bench_name) or "",
        "sha256": compute_bytes_sha256(raw_bytes) if raw_bytes else "",
        "rgb_hash": compute_normalized_rgb_hash(img),
        "dhash64": f"{compute_dhash64(img):016x}",
    }


def scan_local_benchmark_dir(bench_dir: str):
    image_records = []
    text_ngrams = set()
    if not os.path.isdir(bench_dir):
        return image_records, text_ngrams

    for jsonl_path in sorted(glob.glob(os.path.join(bench_dir, "**", "*.jsonl"), recursive=True)):
        bname = os.path.splitext(os.path.basename(jsonl_path))[0]
        base_dir = os.path.dirname(jsonl_path)
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                q_txt = str(rec.get("question") or rec.get("prompt") or "")
                if len(q_txt) >= 16:
                    for h in extract_char_ngrams(q_txt, n=13):
                        text_ngrams.add(h.hex())
                img_rel = rec.get("image") or rec.get("image_path")
                if isinstance(img_rel, str) and img_rel:
                    full_p = img_rel if os.path.isabs(img_rel) else os.path.join(base_dir, img_rel)
                    if os.path.exists(full_p):
                        try:
                            with open(full_p, "rb") as image_file:
                                raw = image_file.read()
                            im = Image.open(io.BytesIO(raw)).convert("RGB")
                            image_records.append(fingerprint_pil_image(im, raw, full_p, bname))
                        except (OSError, ValueError) as exc:
                            print(f"[Holdout Warning] Cannot read {full_p}: {exc}")
                    else:
                        print(f"[Holdout Warning] Missing {full_p}")
    return image_records, text_ngrams


def pull_hf_benchmarks(cache_dir: str):
    from datasets import load_dataset

    specs = [
        ("HuggingFaceM4/ChartQA", None, "test", "image", "query", "chartqa_test"),
        ("echo840/OCRBench", None, "test", "image", "question", "ocrbench"),
        ("lmms-lab/POPE", "default", "test", "image", "question", "pope"),
        ("AI4Math/MathVista", None, "testmini", "decoded_image", "question", "mathvista_testmini"),
    ]
    image_records = []
    text_ngrams = set()
    for repo_id, subset, split, img_col, q_col, tag in specs:
        try:
            print(f"[Holdout] Pulling {repo_id} ({split}) ...")
            ds = load_dataset(repo_id, subset, split=split, cache_dir=cache_dir)
            for idx, row in enumerate(ds):
                q_txt = str(row.get(q_col) or "")
                if len(q_txt) >= 20:
                    for h in extract_char_ngrams(q_txt, n=13):
                        text_ngrams.add(h.hex())
                im_obj = row.get(img_col)
                if isinstance(im_obj, Image.Image):
                    image_records.append(fingerprint_pil_image(im_obj, b"", f"{tag}_{idx}", tag))
                elif isinstance(im_obj, dict) and im_obj.get("bytes"):
                    raw = im_obj["bytes"]
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    image_records.append(fingerprint_pil_image(im, raw, im_obj.get("path") or f"{tag}_{idx}", tag))
        except Exception as exc:
            print(f"[Holdout Warning] Skipped {repo_id}: {exc}")
    return image_records, text_ngrams


def main():
    parser = argparse.ArgumentParser(description="Build global benchmark decontamination index")
    parser.add_argument("--holdout_dir", type=str, default=DEFAULT_HOLDOUT_DIR)
    parser.add_argument("--pull_online", type=int, default=0, help="1 to pull HF evaluation sets immediately")
    parser.add_argument("--cache_dir", type=str, default=os.getenv("HF_HOME"))
    args = parser.parse_args()

    os.makedirs(args.holdout_dir, exist_ok=True)
    img_recs, txt_grams = scan_local_benchmark_dir(args.holdout_dir)
    if args.pull_online == 1:
        online_imgs, online_txt = pull_hf_benchmarks(args.cache_dir)
        img_recs.extend(online_imgs)
        txt_grams.update(online_txt)

    out_file = os.path.join(args.holdout_dir, "holdout_index.json")
    payload = {
        "num_image_fingerprints": len(img_recs),
        "num_text_13grams": len(txt_grams),
        "images": img_recs,
        "text_13grams": sorted(txt_grams),
    }
    tmp = out_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_file)
    print(
        f"[Holdout Done] Wrote {len(img_recs)} image fingerprints and {len(txt_grams)} text 13-grams -> {out_file}"
    )


if __name__ == "__main__":
    main()
