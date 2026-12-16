"""Prepare the named Jllama-Vision training sources for build_datasets.sh."""
import argparse
import gzip
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from scripts.prepare_public_vlm import dump_line, media, parquet_rows, qa, stage_media


PARQUET_SFT = ("llava_300k_en", "llava_300k_zh", "rects_zh_ocr", "tallyqa")
BASE_SFT = ("chartqa", "docvqa", "refcoco")
COCO_NAME = re.compile(r"(?:COCO_\w+_)?(\d{12})\.jpg", re.I)


def json_array(path):
    import ijson

    with path.open("rb") as handle:
        yield from ijson.items(handle, "item")


def json_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def turns(messages):
    result = []
    for turn in messages or []:
        role = turn.get("role") or turn.get("from")
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        value = turn.get("content", turn.get("value", ""))
        if isinstance(value, list):
            value = "".join("<image>" if part.get("type") == "image" else (part.get("text") or "")
                            for part in value)
        if role not in {"system", "user", "assistant"} or not isinstance(value, str):
            return []
        result.append(dict(role=role, content=value))
    if not result or result[-1]["role"] != "assistant":
        return []
    return result


def coco_id(path):
    match = COCO_NAME.fullmatch(Path(path or "").name)
    return match.group(1) if match else None


class ArchiveImages:
    """Resolve one upstream JPEG by either its ZIP member name or a unique basename."""

    def __init__(self, path):
        self.archive = ZipFile(path)
        self.by_name = {}
        for member in self.archive.infolist():
            name = Path(member.filename).name
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                self.by_name[name] = None if name in self.by_name else member

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.archive.close()

    def get(self, path):
        member = self.archive.NameToInfo.get(path)
        if member is None:
            name = Path(path).name
            member = self.by_name.get(name) or self.by_name.get(f"{coco_id(path)}.jpg")
        if member is None:
            return None
        origin = Path(member.filename).name
        identifier = coco_id(origin)
        if identifier and "coco" in path.lower():
            origin = f"COCO_train2017_{identifier}.jpg"
        return dict(bytes=self.archive.read(member), path=origin)


def write_archive_sft(raw, out, source, rows, archives, limits=None):
    counts = Counter()
    staging = out.with_suffix(".jsonl.part")
    with staging.open("w", encoding="utf-8") as dst:
        for idx, row in enumerate(rows):
            image_path = row.get("image")
            if not isinstance(image_path, str) or not image_path:
                continue
            tag = "coco" if image_path.startswith("coco/") else "lcs"
            if len(archives) == 1:
                tag = next(iter(archives))
            if limits and counts[tag] >= limits[tag]:
                if all(counts[name] >= limit for name, limit in limits.items()):
                    break
                continue
            messages = turns(row.get("conversations"))
            item = archives[tag].get(image_path) if messages else None
            identifier = coco_id(image_path) if tag == "coco" else None
            images = stage_media(raw, [item], identifier) if item else []
            if not images:
                continue
            dump_line(dst, dict(id=f"{source}_{idx}", source=source, images=images, conversations=messages))
            counts[tag] += 1
    if not counts.total():
        raise ValueError(f"No usable rows from {source}")
    staging.replace(out)
    return dict(counts)


def build_sharegpt4v(raw, sources):
    lcs_path = sources / "llava_lcs/images.zip"
    if not lcs_path.is_file():
        lcs_path = sources / "llava_lcs/images.selected.zip"
    with ArchiveImages(sources / "coco/train2017.zip") as coco, ArchiveImages(lcs_path) as lcs:
        archives = dict(coco=coco, lcs=lcs)
        pt = json_array(sources / "sharegpt4v/share-captioner_coco_lcs_sam_1246k_1107.json")
        pt = (row for row in pt if str(row.get("image")).startswith(("coco/", "llava/")))
        print("ShareGPT4V-PT", write_archive_sft(raw, raw / "stage1.jsonl", "sharegpt4v_pt", pt,
                                              archives, limits=dict(coco=95000, lcs=60000)), flush=True)
        sft = json_array(sources / "sharegpt4v/sharegpt4v_instruct_gpt4-vision_cap100k.json")
        sft = (row for row in sft if str(row.get("image")).startswith(("coco/", "llava/")))
        out = raw / "stage2_parts/sharegpt4v_instruct.jsonl"
        print("ShareGPT4V-Instruct", write_archive_sft(raw, out, "sharegpt4v_instruct", sft, archives), flush=True)


def build_llava_instruct(raw, sources):
    with ArchiveImages(sources / "coco/train2017.zip") as archive:
        rows = json_array(sources / "llava_instruct/llava_instruct_150k.json")
        out = raw / "stage2_parts/llava_instruct_150k.jsonl"
        print("LLaVA-Instruct-150K", write_archive_sft(raw, out, "llava_instruct_150k", rows,
                                                    dict(coco=archive)), flush=True)


def build_llava_zh(raw, sources):
    with ArchiveImages(sources / "coco/train2017.zip") as archive:
        rows = json_array(sources / "llava_zh/llava_instruct_150k_zh.json")
        out = raw / "stage2_parts/llava_300k_zh.jsonl"
        print("OpenBMB LLaVA Chinese", write_archive_sft(raw, out, "llava_300k_zh", rows,
                                                       dict(coco=archive)), flush=True)


def build_llavar(raw, sources):
    with ArchiveImages(sources / "llavar/finetune.zip") as archive:
        rows = json_array(sources / "llavar/llava_instruct_150k_llavar_20k.json")
        out = raw / "stage2_parts/llavar_ocr.jsonl"
        print("LLaVAR", write_archive_sft(raw, out, "llavar_ocr", rows, dict(llavar=archive)), flush=True)


def parquet_turns(row, source):
    if source in {"llava_300k_en", "llava_300k_zh"}:
        messages = turns(row.get("messages") or row.get("conversations"))
        if messages:
            yield messages
    elif source == "rects_zh_ocr":
        boxes = zip(row["bboxes"], row["texts"], strict=True)
        ordered = sorted(boxes, key=lambda item: (item[0][1], item[0][0]))
        lines = [s.strip() for _, s in ordered if s and s.strip() and s.strip() != "###"]
        if any(re.search(r"[\u3400-\u9fff]", line) for line in lines):
            yield qa("请转录图中可辨识的文字。", "\n".join(lines))
    else:
        for question in row["texts"]:
            if question["user"] and question["assistant"]:
                yield qa(question["user"], question["assistant"])


def build_parquet_sft(raw, sources, source):
    out = raw / f"stage2_parts/{source}.jsonl"
    staging = out.with_suffix(".jsonl.part")
    count = 0
    with staging.open("w", encoding="utf-8") as dst:
        for idx, row in enumerate(parquet_rows(sources / source)):
            candidates = list(parquet_turns(row, source))
            if not candidates:
                continue
            payload = media(row)
            identifier = coco_id(payload[0].get("path")) if payload and isinstance(payload[0], dict) else None
            images = stage_media(raw, payload, identifier)
            if not images:
                continue
            for turn_idx, messages in enumerate(candidates):
                lang = "zh" if source == "rects_zh_ocr" else "unknown"
                dump_line(dst, dict(id=f"{source}_{idx}_{turn_idx}", source=source, images=images,
                                    image_text_lang=lang, conversations=messages))
                count += 1
    if not count:
        raise ValueError(f"No usable rows from {source}")
    staging.replace(out)
    print(source, count, flush=True)


def merge_sft(base, raw):
    names = (*BASE_SFT, "llava_instruct_150k", "llava_300k_en", "llava_300k_zh",
             "sharegpt4v_instruct", "llavar_ocr", "rects_zh_ocr", "tallyqa")
    counts = Counter()
    english = set()
    stage = raw / "stage2.jsonl.part"
    with stage.open("w", encoding="utf-8") as dst:
        for name in names:
            source_root = base if name in BASE_SFT else raw
            for row in json_lines(source_root / f"stage2_parts/{name}.jsonl"):
                if name in {"llava_instruct_150k", "llava_300k_en"}:
                    content = [(m["role"], " ".join(m["content"].replace("<image>", "").split()))
                               for m in row["conversations"]]
                    image_keys = [Path(image).parts[-3:-1] for image in row["images"]]
                    key = hashlib.blake2b(repr((image_keys, content)).encode(), digest_size=16).digest()
                    if name == "llava_300k_en" and key in english:
                        continue
                    english.add(key)
                if name == "tallyqa" and counts.total() >= 860000:
                    break
                dump_line(dst, row)
                counts[name] += 1
        missing = max(0, 825000 - counts.total())
        if missing:
            for row in itertools.islice(json_lines(base / "stage2_parts/vqav2.jsonl"), missing):
                dump_line(dst, row)
                counts["vqav2"] += 1
    stage.replace(raw / "stage2.jsonl")
    print("Stage 2 mixture", dict(counts), flush=True)


def build_dpo(base, raw, sources):
    quota = dict(rlaif_v=43000, rlhf_v=5500, ultrafeedback=6500, ultrafeedback_zh=6500)
    rng = random.Random(42)
    groups = {key: [] for key in quota}
    for row in json_lines(base / "dpo.jsonl"):
        groups[row["source"]].append(row)
    for idx, row in enumerate(parquet_rows(sources / "ultrafeedback_zh")):
        prompt, chosen, rejected = (row[name] for name in ("instruction", "chosen_response", "rejected_response"))
        if not all(text and text.strip() for text in (prompt, chosen, rejected)) or chosen.strip() == rejected.strip():
            continue
        groups["ultrafeedback_zh"].append(dict(id=f"ultrafeedback_zh_{idx}", source="ultrafeedback_zh",
                                              images=[], chosen=qa(prompt, chosen), rejected=qa(prompt, rejected)))
    selected = {}
    staging = raw / "dpo.jsonl.part"
    with staging.open("w", encoding="utf-8") as dst:
        for name, size in quota.items():
            sampled = rng.sample(groups[name], min(size, len(groups[name])))
            if not sampled:
                raise ValueError(f"No compatible preference pairs from {name}")
            selected[name] = len(sampled)
            for row in sampled:
                dump_line(dst, row)
    staging.replace(raw / "dpo.jsonl")
    print("DPO mixture", selected, flush=True)


def build_replay(base, raw, sources):
    coig = (row for row in json_lines(base / "text.jsonl") if row["source"] == "coig_cqia")
    stats = Counter()
    staging = raw / "text.jsonl.part"
    with gzip.open(sources / "sft_t2t.sample.jsonl.gz", "rt", encoding="utf-8") as source, staging.open(
            "w", encoding="utf-8") as dst:
        for pair in itertools.zip_longest(map(json.loads, source), coig):
            for row in pair:
                if row is not None:
                    dump_line(dst, row)
                    stats[row["source"]] += 1
    staging.replace(raw / "text.jsonl")
    print("Replay mixture", dict(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--part", choices=(*PARQUET_SFT, "sharegpt4v", "llava_instruct_150k", "llavar",
                                           "merge_sft", "dpo", "replay"), required=True)
    args = parser.parse_args()
    (args.raw / "stage2_parts").mkdir(parents=True, exist_ok=True)
    for name in ("staged_images", "minimind-v_dataset", "Chinese-LLaVA-Vision-Instructions", "LLaVA-CC3M-Pretrain-595K"):
        dest = args.raw / name
        try:
            dest.symlink_to((args.base / name).resolve(), target_is_directory=True)
        except FileExistsError:
            if dest.resolve() != (args.base / name).resolve():
                raise
    if args.part == "llava_300k_zh" and (args.sources / "chinese_equivalent").is_file():
        build_llava_zh(args.raw, args.sources)
    elif args.part in PARQUET_SFT:
        build_parquet_sft(args.raw, args.sources, args.part)
    elif args.part == "sharegpt4v":
        build_sharegpt4v(args.raw, args.sources)
    elif args.part == "llava_instruct_150k":
        build_llava_instruct(args.raw, args.sources)
    elif args.part == "llavar":
        build_llavar(args.raw, args.sources)
    elif args.part == "merge_sft":
        merge_sft(args.base, args.raw)
    elif args.part == "dpo":
        build_dpo(args.base, args.raw, args.sources)
    else:
        build_replay(args.base, args.raw, args.sources)


if __name__ == "__main__":
    main()
