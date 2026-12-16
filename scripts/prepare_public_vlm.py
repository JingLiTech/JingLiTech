"""Convert the staged public Parquet sources into inputs for build_datasets.sh."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from PIL import Image

from scripts.build_benchmark_holdout import fingerprint_pil_image
from scripts.dedup_utils import extract_char_ngrams


HOLDOUT_FIELDS = {
    "chartqa": ("image", "query", "label"),
    "docvqa": ("image", "question", "answers"),
    "mathvista": ("decoded_image", "query", "answer"),
    "mmbench_cn": ("image", "question", "answer"),
    "ocrbench": ("image", "question", "answer"),
    "pope": ("image", "question", "answer"),
    "refcoco": ("image", "question", "answer"),
}
INSTRUCTION_SOURCES = ("vqav2", "ai2d", "chartqa", "docvqa", "st_vqa", "refcoco", "synthdog_zh_ocr", "llava_cot")


def parquet_rows(folder, offset=0):
    for path in sorted(folder.rglob("*.parquet")):
        with pq.ParquetFile(path) as parquet:
            for group in range(parquet.num_row_groups):
                size = parquet.metadata.row_group(group).num_rows
                if offset >= size:
                    offset -= size
                    continue
                for batch in parquet.iter_batches(batch_size=16, row_groups=[group], use_threads=False):
                    if offset >= batch.num_rows:
                        offset -= batch.num_rows
                        continue
                    yield from batch.slice(offset).to_pylist()
                    offset = 0


def dump_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def qa(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def media(row):
    if "images" in row:
        return row["images"] or []
    return [row["image"]] if row.get("image") else []


def stage_media(raw_root, items, coco_id=None):
    paths = []
    for item in items:
        raw = item.get("bytes") if isinstance(item, dict) else None
        if not raw:
            return []
        try:
            with Image.open(io.BytesIO(raw)) as image:
                width, height = image.size
                if min(width, height) < 16 or max(width, height) > 8 * min(width, height):
                    return []
                image_format = (image.format or "").lower()
                image.verify()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            return []
        digest = hashlib.sha256(raw).hexdigest()
        origin = Path(item.get("path") or "").name
        if coco_id is not None:
            origin = f"COCO_train2014_{int(coco_id):012d}.jpg"
        filename = origin if re.fullmatch(r"COCO_\w+_\d+\.jpg", origin, re.I) else f"{digest}.{image_format or 'img'}"
        rel = Path("staged_images") / digest[:2] / digest[2:12] / filename
        path = raw_root / rel
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.part")
            tmp.write_bytes(raw)
            tmp.replace(path)
        paths.append(rel.as_posix())
    return paths


def instruction_turns(source, row):
    if source == "chartqa":
        if row["label"]:
            yield qa(row["query"], str(row["label"][0]))
    elif source == "refcoco":
        for entry in row["qa"]:
            box = entry["choices_list"][entry["labels"]]
            yield qa(f"Locate {entry['inputs']}. Return its bounding box.", f"<|box_start|>{box}<|box_end|>")
    elif source == "synthdog_zh_ocr":
        text = json.loads(row["ground_truth"])["gt_parse"]["text_sequence"]
        if text:
            yield qa("请转录图片中的文字。", text)
    elif source == "llava_cot":
        yield [
            {"role": "user" if turn["from"] in {"user", "human"} else "assistant", "content": turn["value"]}
            for turn in row["conversations"]
        ]
    else:
        for pair in row["texts"]:
            if pair["user"] and pair["assistant"]:
                yield qa(pair["user"], pair["assistant"])


def build_instructions(raw, sources, selected=INSTRUCTION_SOURCES, destination=None, offset=0):
    counts = Counter()
    out = destination or raw / "stage2.jsonl"
    staging = out.with_suffix(".jsonl.part")
    if offset and len(selected) != 1:
        raise ValueError("Resuming conversion requires exactly one instruction source")
    with staging.open("a" if offset else "w", encoding="utf-8") as dst:
        for source in selected:
            for idx, row in enumerate(parquet_rows(sources / source, offset), start=offset):
                coco_id = row["image_group_id"].split(":")[-1] if source == "refcoco" else None
                turns = list(instruction_turns(source, row))
                images = stage_media(raw, media(row), coco_id) if turns else []
                if not images:
                    continue
                lang = "zh" if source == "synthdog_zh_ocr" else "en" if source in {"docvqa", "st_vqa", "chartqa"} else "unknown"
                for qid, messages in enumerate(turns):
                    dump_line(dst, dict(id=f"{source}_{idx}_{qid}", source=source, images=images,
                                        image_text_lang=lang, conversations=messages))
                    counts[source] += 1
            print("SFT", source, counts[source], flush=True)
    if counts:
        staging.replace(out)
    return counts


def build_preferences(raw, sources):
    counts = Counter()
    out = raw / "dpo.jsonl"
    staging = out.with_suffix(".jsonl.part")
    with staging.open("w", encoding="utf-8") as dst:
        for source in ("rlaif_v", "rlhf_v", "ultrafeedback"):
            for idx, row in enumerate(parquet_rows(sources / source)):
                if source == "ultrafeedback":
                    chosen, rejected = row["chosen"], row["rejected"]
                    if not chosen or not rejected or chosen[:-1] != rejected[:-1] or chosen[-1] == rejected[-1]:
                        continue
                    prompt_hash = hashlib.sha256(row["prompt_id"].encode()).digest()
                    if prompt_hash[0] >= 51:
                        continue
                    images = []
                else:
                    pair = json.loads(row["text"]) if source == "rlhf_v" else row
                    if not all(pair.get(key) for key in ("question", "chosen", "rejected")) or pair["chosen"] == pair["rejected"]:
                        continue
                    images = stage_media(raw, media(row))
                    if not images:
                        continue
                    chosen, rejected = (qa(pair["question"], pair[k]) for k in ("chosen", "rejected"))
                dump_line(dst, dict(id=f"{source}_{idx}", source=source, images=images, chosen=chosen, rejected=rejected))
                counts[source] += 1
            print("DPO", source, counts[source], flush=True)
    if counts:
        staging.replace(out)
    return counts


def build_replay(raw, sources):
    counts = Counter()
    out = raw / "text.jsonl"
    staging = out.with_suffix(".jsonl.part")
    with staging.open("w", encoding="utf-8") as dst:
        for idx, row in enumerate(parquet_rows(sources / "replay_en")):
            turns = row["messages"]
            if turns and turns[-1]["role"] == "assistant":
                dump_line(dst, dict(id=f"replay_en_{idx}", source="ultrafeedback_sft", images=[], conversations=turns))
                counts["ultrafeedback_sft"] += 1
        for path in sorted((sources / "replay_zh").glob("*.jsonl")):
            with path.open(encoding="utf-8") as src:
                for idx, line in enumerate(src):
                    row = json.loads(line)
                    prompt = "\n".join(s.strip() for s in (row["instruction"], row.get("input") or "") if s.strip())
                    if prompt and row.get("output"):
                        dump_line(dst, dict(id=f"replay_zh_{path.stem}_{idx}", source="coig_cqia", images=[],
                                            conversations=qa(prompt, row["output"])))
                        counts["coig_cqia"] += 1
    if counts:
        staging.replace(out)
    return counts


def build_holdout(sources, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    images, ngrams, counts = {}, set(), Counter()
    for source, (image_key, question_key, answer_key) in HOLDOUT_FIELDS.items():
        output = out_dir / f"{source}.jsonl"
        tmp = output.with_suffix(".jsonl.part")
        with tmp.open("w", encoding="utf-8") as dst:
            for row in parquet_rows(sources / f"holdout_{source}"):
                image = row[image_key]
                if not image or not image.get("bytes"):
                    continue
                raw = image["bytes"]
                question = row[question_key]
                answers = row[answer_key]
                if source == "mmbench_cn":
                    context = row["hint"]
                    options = "\n".join(f"{key}. {row[key]}" for key in "ABCD" if row.get(key))
                    question = "\n".join(part for part in (context, question, options) if part)
                name = image.get("path") or row.get("file_name") or row.get("image_source") or ""
                digest = hashlib.sha256(raw).hexdigest()
                rel = Path("images") / digest[:2] / digest
                dest = out_dir / rel
                if (source, digest) not in images:
                    try:
                        with Image.open(io.BytesIO(raw)) as pil:
                            images[source, digest] = fingerprint_pil_image(pil, raw, name, source)
                    except (OSError, ValueError, Image.DecompressionBombError):
                        continue
                    if not dest.is_file():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(raw)
                for text in (row.get("question"), question):
                    if text:
                        ngrams.update(extract_char_ngrams(text))
                if source == "refcoco":
                    x, y, w, h = row["bbox"]
                    with Image.open(io.BytesIO(raw)) as pil:
                        iw, ih = pil.size
                    box = [round(1000 * value / scale) for value, scale in ((x, iw), (y, ih), (x + w, iw), (y + h, ih))]
                    answers = [f"<|box_start|>{box}<|box_end|>"]
                dump_line(dst, dict(question=question, answers=answers if isinstance(answers, list) else [answers],
                                    image=rel.as_posix()))
                counts[source] += 1
        if counts[source]:
            tmp.replace(output)
        else:
            tmp.unlink()
        print("Holdout", source, counts[source], flush=True)
    for row in parquet_rows(sources / "holdout_ceval"):
        ngrams.update(extract_char_ngrams(row["question"]))
        counts["ceval"] += 1
    for path in sorted((sources / "holdout_cmmlu").glob("*.zip")):
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith(".csv"):
                    continue
                with archive.open(name) as item, io.TextIOWrapper(item, encoding="utf-8-sig") as handle:
                    for row in csv.DictReader(handle):
                        ngrams.update(extract_char_ngrams(row["Question"]))
                        counts["cmmlu"] += 1
    if counts.total():
        out = out_dir / "holdout_index.json"
        tmp = out.with_suffix(".json.part")
        tmp.write_text(json.dumps(dict(images=list(images.values()), text_13grams=sorted(n.hex() for n in ngrams),
                                       num_image_fingerprints=len(images), num_text_13grams=len(ngrams),
                                       benchmark_rows=counts), ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, default=Path("dataset/benchmark_holdout"))
    parser.add_argument("--part", choices=("sft", "dpo", "replay", "holdout"), action="append")
    args = parser.parse_args()
    sources = args.raw / "sources"
    operations = dict(sft=lambda: build_instructions(args.raw, sources),
                      dpo=lambda: build_preferences(args.raw, sources),
                      replay=lambda: build_replay(args.raw, sources),
                      holdout=lambda: build_holdout(sources, args.holdout))
    for part in args.part or operations:
        counts = operations[part]()
        if not counts.total():
            raise SystemExit(f"No {part} rows converted from {sources}")
        print(part, dict(counts), flush=True)


if __name__ == "__main__":
    main()
