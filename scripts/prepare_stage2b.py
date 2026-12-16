"""Download and prepare open Japanese OCR and fabric localization data for Stage 2B."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import tarfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pyarrow as pa
from PIL import Image

from dataset.vlm_dataset import assistant_markers
from model.model_vlm import DynamicAnyResProcessor
from model.weights import CACHE, QWEN_DIR, ROOT, config_for, load_tokenizer
from scripts.build_vlm_datasets import save_normalized_image, validate_sequence_fit
from scripts.dataset_job.download import download, downloaded, read_manifest, sha256
from scripts.prepare_public_vlm import dump_line, parquet_rows, qa


MANIFEST = Path(__file__).with_name("dataset_job") / "stage2b.tsv"
SYNTH = "synth_jdoc_ja_ocr"
LUSITANO = "lusitano_v2_defect_box"
SOURCES = {
    SYNTH: dict(publisher="LLM-jp", url="https://huggingface.co/datasets/llm-jp/Synth-JDoc",
                revision="9118d929b9ff4d0e0432b4fe4de459ef4236163f", license="CC BY 4.0"),
    LUSITANO: dict(publisher="Carrilho et al.", url="https://zenodo.org/records/22150068",
                   revision="10.5281/zenodo.22150068", license="CC BY 4.0"),
}


@contextmanager
def open_archive(path):
    with pa.input_stream(str(path), compression="zstd") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            yield archive


def archive_key(member, folder, split, extensions):
    path = PurePosixPath(member.name)
    if member.isfile() and path.parent.parts[-2:] == (folder, split) and path.suffix.lower() in extensions:
        return path.stem
    return None


def yolo_boxes(annotation):
    boxes = set()
    invalid = 0
    for line in annotation.splitlines():
        if not line.strip():
            continue
        category, cx, cy, width, height = line.split()
        if category != "0":
            raise ValueError(f"Expected LUSITANOv2's single defect class, got {category}")
        cx, cy, width, height = map(float, (cx, cy, width, height))
        if not all(map(math.isfinite, (cx, cy, width, height))):
            raise ValueError(f"Non-finite LUSITANOv2 coordinate: {line}")
        box = (max(0., cx - width / 2), max(0., cy - height / 2),
               min(1., cx + width / 2), min(1., cy + height / 2))
        if box[2] <= box[0] or box[3] <= box[1]:
            invalid += 1
            continue
        a, b, c, d = DynamicAnyResProcessor.encode_box_1000(box, 1, 1)
        a, b = min(a, 999), min(b, 999)
        boxes.add((a, b, max(c, a + 1), max(d, b + 1)))
    return sorted(boxes), invalid


def collect_synth(cache, add, stats):
    for row in parquet_rows(cache / "synth_jdoc"):
        text = row["text"].strip()
        raw = row["image"]["bytes"]
        if not text or not raw:
            stats["invalid_rows"] += 1
            continue
        add(SYNTH, str(row["id"]), raw, "按图中的阅读顺序逐字转录全部日文原文，保留数字和符号。", text, "ja")


def collect_lusitano(cache, add, stats):
    folder = cache / "lusitano_v2"
    annotations = {"train": {}, "val": {}}
    with open_archive(folder / "LUSITANOv2_labels.tar.zst") as archive:
        for member in archive:
            for split, entries in annotations.items():
                key = archive_key(member, "labels", split, {".txt"})
                if key is not None:
                    if key in entries:
                        raise ValueError(f"Repeated LUSITANOv2 annotation: {split}/{key}")
                    entries[key] = archive.extractfile(member).read().decode("utf-8-sig")
                    break

    # Preserve the official validation copy if identical bytes also appear in training.
    for split in ("val", "train"):
        entries = annotations[split]
        if not entries:
            raise ValueError(f"No LUSITANOv2 labels found for {split}")
        # Match the paper's one-class transfer cohort by excluding the entire image.
        excluded = {key for key, labels in entries.items()
                    if any(line.split(maxsplit=1)[0] != "0" for line in labels.splitlines() if line.strip())}
        stats[f"{split}_excluded_label_images"] = len(excluded)
        if excluded:
            print(f"LUSITANOv2 {split}: excluding {len(excluded):,} images with labels outside class 0", flush=True)
        seen = set()
        with open_archive(folder / f"LUSITANOv2_images_{split}.tar.zst") as archive:
            for member in archive:
                key = archive_key(member, "images", split, {".tif", ".tiff", ".jpg", ".jpeg", ".png"})
                if key is None:
                    continue
                if key in seen:
                    raise ValueError(f"Repeated LUSITANOv2 image: {split}/{key}")
                seen.add(key)
                if key in excluded:
                    continue
                labels = entries.get(key, "")  # Missing labels are documented defect-free images.
                boxes, invalid = yolo_boxes(labels)
                stats["invalid_boxes"] += invalid
                if invalid and not boxes:
                    stats["unusable_images"] += 1
                    continue
                answer = "\n".join(f"瑕疵 <|box_start|>{json.dumps(box, separators=(',', ':'))}<|box_end|>"
                                   for box in boxes) or "未见瑕疵。"
                if not boxes:
                    stats[f"{split}_negative_inputs"] += 1
                raw = archive.extractfile(member).read()
                add(LUSITANO, f"{split}_{key}", raw, "定位图中所有可见的布匹瑕疵，逐条输出边界框。",
                    answer, "none", split)
        unmatched = set(entries) - seen
        if unmatched:
            raise ValueError(f"LUSITANOv2 {split} labels without images: {len(unmatched)} (e.g. {min(unmatched)})")
        print(f"LUSITANOv2 {split}: {len(seen):,} source images read", flush=True)


def unpack_fabric_pack(path, staging):
    fabric = {"train": [], "val": []}
    release_files = {}
    prefix = ("images", "stage2b_specialized", LUSITANO)
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if member.isdir():
                continue
            if not member.isfile() or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unexpected member in LUSITANOv2 pack: {member.name}")
            if relative.parts[:3] == prefix and relative.suffix == ".jpg":
                destination = staging.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output)
            elif member.name in {"release/train.jsonl", "release/val.jsonl", "release/report.json"}:
                if member.name in release_files:
                    raise ValueError(f"Duplicate manifest in LUSITANOv2 pack: {member.name}")
                release_files[member.name] = archive.extractfile(member).read()
            else:
                raise ValueError(f"Unexpected member in LUSITANOv2 pack: {member.name}")
    for split, rows in fabric.items():
        for line in release_files[f"release/{split}.jsonl"].splitlines():
            row = json.loads(line)
            if row["source"] != LUSITANO or len(row["images"]) != 1:
                raise ValueError(f"Unexpected sample in LUSITANOv2 {split} pack")
            relative = PurePosixPath("images") / row["images"][0]
            if relative.parts[:3] != prefix or ".." in relative.parts or not (staging / relative).is_file():
                raise ValueError(f"LUSITANOv2 pack lacks a sample image: {relative}")
            rows.append(row)
    report = json.loads(release_files["release/report.json"])["sources"][LUSITANO]
    if report["revision"] != SOURCES[LUSITANO]["revision"]:
        raise ValueError("LUSITANOv2 pack uses an unexpected source revision")
    return fabric, {key: value for key, value in report.items() if key not in SOURCES[LUSITANO]}


def wait_for_fabric_pack(cache):
    path = cache / "LUSITANOv2_stage2b.tar"
    checksum = path.with_suffix(".sha256")
    failure = cache / ".lusitano-pack-failed"
    print(f"Waiting for the prepared LUSITANOv2 pack at {path}", flush=True)
    while not (path.is_file() and checksum.is_file()):
        if failure.is_file():
            raise RuntimeError(failure.read_text().strip())
        time.sleep(30)
    print(f"Verifying prepared LUSITANOv2 pack ({path.stat().st_size:,} bytes)", flush=True)
    if sha256(path) != checksum.read_text().strip():
        raise ValueError(f"SHA-256 mismatch for prepared archive: {path}")
    return path


def build(args, staging, fabric_only=False):
    tokenizer = load_tokenizer(args.tokenizer_dir)
    config = config_for(tokenizer, args.tokenizer_dir)
    processor = DynamicAnyResProcessor(config.vision_image_size, config.tokens_per_tile,
                                       config.max_tiles_per_image, config.max_tiles_per_sample,
                                       config.vis_hard_cap, config.gen_reserve_tokens)
    markers = assistant_markers(tokenizer)
    stats = {source: Counter() for source in SOURCES}
    docs, fabric = {}, {"train": [], "val": []}
    seen = set()

    def add(source, key, raw, question, answer, image_lang, split=None):
        digest = hashlib.sha256(raw).hexdigest()
        signature = (source, digest)
        if signature in seen:
            stats[source]["duplicates"] += 1
            return
        # Fabric inputs already use a 768-pixel-wide tile canvas at training time.
        edge = 768 if source == LUSITANO else 1536
        path = f"stage2b_specialized/{source}/edge{edge}/{digest[:2]}/{digest}.jpg"
        try:
            with Image.open(io.BytesIO(raw)) as image:
                _, _, size = save_normalized_image(image, path, str(staging / "images"), max_edge_cap=edge)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            stats[source]["invalid_images"] += 1
            return
        row = dict(id=f"{source}_{key}", source=source, images=[path], image_sizes=[list(size)],
                   image_text_lang=image_lang, instruction_lang="zh", conversations=qa(question, answer))
        if validate_sequence_fit(row, tokenizer, processor, markers, 2048) is None:
            stats[source]["invalid_sequences"] += 1
            (staging / "images" / path).unlink()
            return
        seen.add(signature)
        if split is None:
            docs[digest] = row
        else:
            fabric[split].append(row)
        stats[source]["accepted"] += 1
        if stats[source]["accepted"] % 1000 == 0:
            print(f"{source}: accepted {stats[source]['accepted']:,} samples", flush=True)

    if not fabric_only:
        print("Converting Synth-JDoc full-page Japanese transcription", flush=True)
        collect_synth(args.cache_dir, add, stats[SYNTH])
        if len(docs) < 2:
            raise ValueError("Synth-JDoc needs at least two usable documents")
    if args.wait_for_lusitano_pack:
        fabric, stats[LUSITANO] = unpack_fabric_pack(wait_for_fabric_pack(args.cache_dir), staging)
    else:
        print("Converting LUSITANOv2 official validation and training partitions", flush=True)
        collect_lusitano(args.cache_dir, add, stats[LUSITANO])
    if not all(fabric.values()):
        raise ValueError("LUSITANOv2 needs usable images in both official splits")
    order = sorted(docs)
    boundary = max(1, min(len(order) - 1, round(len(order) * args.val_ratio)))
    release = staging / "release"
    release.mkdir()
    split_sizes = {}
    for split, keys in (("train", order[boundary:]), ("val", order[:boundary])):
        rows = [docs[key] for key in keys] + fabric[split]
        with (release / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                dump_line(handle, row)
        stats[SYNTH][f"{split}_samples"] = len(keys)
        stats[LUSITANO][f"{split}_samples"] = len(fabric[split])
        split_sizes[split] = len(rows)
    report = dict(**split_sizes, synth_val_ratio=args.val_ratio,
                  sources={source: {**data, **stats[source]} for source, data in SOURCES.items()})
    (release / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def publish(args, staging):
    output = args.dataset_dir / "stage2b_specialized"
    if output.exists() and not output.is_symlink():
        raise ValueError(f"Expected a managed symlink or unused path: {output}")
    release = staging / "release"
    fingerprint = hashlib.sha256()
    for path in sorted(release.iterdir()):
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    rel_target = Path(".stage2b_builds") / fingerprint.hexdigest()
    target = args.dataset_dir / rel_target
    target.parent.mkdir(exist_ok=True)
    img_root = args.images_root or args.dataset_dir / "images"
    for path in (staging / "images").rglob("*.jpg"):
        dest = img_root / path.relative_to(staging / "images")
        if dest.is_file():
            continue
        dest.parent.mkdir(exist_ok=True, parents=True)
        part = dest.with_suffix(f".{os.getpid()}.part")
        shutil.copyfile(path, part)
        part.replace(dest)
    print("Waiting for the training lock before publishing Stage 2B data", flush=True)
    with (ROOT / "logs/train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            release.replace(target)
        link = staging / "current"
        link.symlink_to(rel_target, target_is_directory=True)
        link.replace(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE / "stage2b_open_sources")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--images-root", type=Path, help="Use the same root as the trainer if customized")
    parser.add_argument("--tokenizer-dir", type=Path, default=QWEN_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation fraction for Synth-JDoc")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true")
    mode.add_argument("--build-only", action="store_true")
    mode.add_argument("--wait-for-lusitano", action="store_true",
                      help="Download Synth-JDoc and wait for separately transferred LUSITANOv2 archives")
    mode.add_argument("--wait-for-lusitano-pack", action="store_true",
                      help="Download Synth-JDoc, then merge a separately prepared LUSITANOv2 pack")
    mode.add_argument("--pack-lusitano", type=Path, metavar="OUTPUT",
                      help="Convert cached LUSITANOv2 and save a portable training pack as a tar archive")
    args = parser.parse_args(argv)
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be between 0 and 1")
    args.cache_dir = args.cache_dir.resolve()
    print(f"Stage 2B source cache: {args.cache_dir}", flush=True)
    entries = read_manifest(MANIFEST)
    lusitano = [entry for entry in entries if entry[0].startswith("lusitano_v2/")]
    if args.pack_lusitano:
        for name, size, digest, _ in lusitano:
            path = args.cache_dir / name
            print(f"Verifying {path}", flush=True)
            if not downloaded(path, size) or (digest != "-" and sha256(path) != digest):
                raise ValueError(f"Missing or corrupt source file: {path}")
        output = args.pack_lusitano.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".stage2b-pack-", dir=output.parent) as temp:
            staging = Path(temp)
            report = build(args, staging, fabric_only=True)
            archive_path = staging / "pack.tar"
            with tarfile.open(archive_path, "w:") as archive:
                archive.add(staging / "images", arcname="images")
                archive.add(staging / "release", arcname="release")
            checksum_path = staging / "pack.sha256"
            checksum_path.write_text(sha256(archive_path) + "\n")
            archive_path.replace(output)
            checksum_path.replace(output.with_suffix(".sha256"))
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"Prepared LUSITANOv2 pack: {output} ({output.stat().st_size:,} bytes)", flush=True)
        return
    transferred = [entry for entry in entries if entry[0].startswith("lusitano_v2/")] if args.wait_for_lusitano else []
    if args.wait_for_lusitano_pack:
        entries = [entry for entry in entries if entry not in lusitano]
    if not args.build_only:
        skip = lusitano if args.wait_for_lusitano_pack else transferred
        download(args.cache_dir, MANIFEST, skip={entry[0] for entry in skip})
    if args.download_only:
        return
    if transferred:
        pending = [(name, size) for name, size, _, _ in transferred if not downloaded(args.cache_dir / name, size)]
        previous = None
        while pending:
            if pending != previous:
                print("Waiting for LUSITANOv2 transfer:", ", ".join(name for name, _ in pending), flush=True)
                previous = pending
            failure = args.cache_dir / ".lusitano-transfer-failed"
            if failure.is_file():
                raise RuntimeError(failure.read_text().strip())
            time.sleep(30)
            pending = [(name, size) for name, size in pending if not downloaded(args.cache_dir / name, size)]
    verified = {entry[0] for entry in (entries if args.build_only else transferred)}
    for name, size, digest, _ in entries:
        if not downloaded(args.cache_dir / name, size):
            raise ValueError(f"Missing or incomplete pinned source file: {args.cache_dir / name}")
        if name in verified and digest != "-":
            print(f"Verifying {name}", flush=True)
            if sha256(args.cache_dir / name) != digest:
                raise ValueError(f"SHA-256 mismatch: {args.cache_dir / name}")
    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".stage2b-", dir=args.dataset_dir) as temp:
        staging = Path(temp)
        report = build(args, staging)
        output = publish(args, staging)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"Published Stage 2B supplement: {output}", flush=True)


if __name__ == "__main__":
    main()
