"""Fetch and build the named Jllama-Vision dataset recipe on CPU."""
import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import snapshot_download

from scripts.dataset_job.download import HERE, download
from scripts.prepare_public_vlm import build_instructions


CC3M = Path("LLaVA-CC3M-Pretrain-595K/images.zip")
BASE_SFT = ("chartqa", "docvqa", "refcoco", "vqav2")
RECIPE_PARTS = ("llavar", "rects_zh_ocr", "tallyqa", "dpo", "replay", "sharegpt4v",
                "llava_instruct_150k", "llava_300k_en", "llava_300k_zh")


def extract_cc3m(base):
    images = (base / CC3M).with_suffix("")
    marker = images / ".extracted"
    if marker.is_file():
        return
    images.mkdir(parents=True, exist_ok=True)
    count = 0
    with ZipFile(base / CC3M) as archive:
        for entry in archive.infolist():
            filename = Path(entry.filename).name
            if not re.fullmatch(r"GCC_(?:train|val)_\d+\.jpg", filename, re.I):
                continue
            target = images / filename
            if not target.is_file() or target.stat().st_size != entry.file_size:
                part = target.with_suffix(".jpg.part")
                with archive.open(entry) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                part.replace(target)
            count += 1
    if not count:
        raise ValueError("The CC3M archive contains no expected JPEG files")
    marker.write_text(f"{count}\n")
    print(f"Extracted {count:,} CC3M JPEGs", flush=True)


def sample_replay(source, sample):
    sample.parent.mkdir(parents=True, exist_ok=True)
    temporary = sample.with_suffix(".gz.part")
    count = 0
    with source.open("rb") as src, gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as dst:
        for index, line in enumerate(src):
            if index % 45 != 31:
                continue
            record = json.loads(line)
            messages = record.get("conversations")
            if messages and messages[-1].get("role") == "assistant":
                row = dict(id=f"sft_t2t_{index}", source="sft_t2t", images=[], conversations=messages)
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    if not count:
        raise ValueError(f"No replay conversations sampled from {source}")
    temporary.replace(sample)
    print(f"Sampled {count:,} sft_t2t conversations", flush=True)


def run_logged(log, *command):
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, check=True, stdout=handle, stderr=subprocess.STDOUT)


def prepare_base(base, logs, dataset):
    extract_cc3m(base)
    groups = (("holdout", dataset / "benchmark_holdout/holdout_index.json"),
              ("dpo", base / "dpo.jsonl"), ("replay", base / "text.jsonl"))
    for name, output in groups:
        if not output.is_file():
            run_logged(logs / f"dataset-base-{name}.log", sys.executable, "-m", "scripts.prepare_public_vlm",
                       "--raw", str(base), "--holdout", str(dataset / "benchmark_holdout"), "--part", name)
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"No prepared output for {name}. Inspect logs/dataset-base-{name}.log")
    parts = base / "stage2_parts"
    parts.mkdir(exist_ok=True)
    for name in BASE_SFT:
        path = parts / f"{name}.jsonl"
        if not path.is_file():
            counts = build_instructions(base, base / "sources", (name,), path)
            if not counts.total():
                raise RuntimeError(f"No usable records from {name}")


def prepare_named(base, sources, raw, logs):
    marks = raw / "completed"
    marks.mkdir(parents=True, exist_ok=True)

    def prepare(name):
        args = (sys.executable, "-m", "scripts.prepare_recipe_data", "--base", str(base),
                "--sources", str(sources), "--raw", str(raw), "--part", name)
        if name == "llava_300k_en":
            shared = raw / "stage2_parts/llava_300k_en.jsonl"
            if not shared.exists():
                shared.symlink_to("llava_instruct_150k.jsonl")
        else:
            run_logged(logs / f"recipe-{name}.log", *args)
        (marks / name).touch()

    with ThreadPoolExecutor(2) as pool:
        work = {name: pool.submit(prepare, name) for name in RECIPE_PARTS
                if name != "llava_300k_en" and not (marks / name).is_file()}
        for job in work.values():
            job.result()
    prepare("llava_300k_en")
    prepare("merge_sft")


def copy_for_publish(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def publish(output, dataset, logs, cache):
    report = json.loads((output / "val/build_report.json").read_text())
    backup = cache / "dataset-backups" / time.strftime("%Y%m%d-%H%M%S")
    for name in (*[name + ".jsonl" for name in report["counts"]], "val/build_report.json"):
        source, target = output / name, dataset / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            prior = backup / name
            prior.parent.mkdir(parents=True, exist_ok=True)
            copy_for_publish(target, prior)
        temporary = target.with_suffix(target.suffix + ".publish.part")
        temporary.unlink(missing_ok=True)
        copy_for_publish(source, temporary)
        temporary.replace(target)
    print(f"Verified dataset published at {dataset}. Full checks: {logs / 'recipe-verify.log'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-t2t", type=Path, default=os.getenv("SFT_T2T") or None,
                        help="Original sft_t2t.jsonl when the prepared replay sample is absent")
    parser.add_argument("--download-only", action="store_true", help="Download inputs without building JSONL splits")
    args = parser.parse_args()
    root = Path.cwd()
    cache = Path(os.environ.get("JLLAMA_CACHE", root / ".cache")).resolve()
    logs, dataset = root / "logs", root / "dataset"
    base, sources, raw = (cache / n for n in ("raw_vlm", "recipe_sources", "recipe_raw"))
    logs.mkdir(exist_ok=True)
    sources.mkdir(parents=True, exist_ok=True)
    sample = sources / "sft_t2t.sample.jsonl.gz"
    if args.sft_t2t:
        if not sample.is_file():
            sample_replay(Path(args.sft_t2t), sample)
        else:
            print(f"Reusing replay sample {sample}", flush=True)
    if not args.download_only and not sample.is_file():
        parser.error(f"Supply --sft-t2t /path/to/sft_t2t.jsonl or populate {sample}")

    selection = sources / "llava_lcs/images.selected.zip"
    selection_log = selection.with_suffix(".json")
    skip = {"llava_lcs/images.zip"} if selection.is_file() and selection_log.is_file() else set()
    with ThreadPoolExecutor(2) as pool:
        base_job = pool.submit(download, base, HERE / "core.tsv")
        named_job = pool.submit(download, sources, HERE / "recipe.tsv", skip)
        base_job.result()
        named_job.result()
    print("Prepared pinned source files", flush=True)
    if args.download_only:
        return

    snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
                      allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                                      "merges.txt", "generation_config.json", "LICENSE"],
                      local_dir=str(cache / "upstream/Qwen3-0.6B"))
    # These pinned LLaVA and OpenBMB source files match the 157,712 conversations
    # in each BUAADreamer language split. Both use the verified COCO ZIP.
    for name in ("english_equivalent", "chinese_equivalent"):
        (sources / name).touch()

    prepare_base(base, logs, dataset)
    prepare_named(base, sources, raw, logs)
    output = cache / "recipe_ready"
    images = (dataset / "images").resolve()
    images.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    if not (output / "images").exists():
        (output / "images").symlink_to(images, target_is_directory=True)
    print("Starting the CPU dataset build. See logs/recipe-build.log.", flush=True)
    run_logged(logs / "recipe-build.log", "bash", "./build_datasets.sh", "--raw_vlm_dir", str(raw),
               "--out_dir", str(output), "--images_root", str(images), "--min_free_gib", "30")
    run_logged(logs / "recipe-verify.log", sys.executable, "-m", "scripts.dataset_job.verify", str(output))
    publish(output, dataset, logs, cache)


if __name__ == "__main__":
    main()
