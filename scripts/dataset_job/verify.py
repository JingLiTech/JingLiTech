"""Validate the built dataset files against their published report."""
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
report = json.loads((root / "val/build_report.json").read_text(encoding="utf-8"))
counts = report["counts"]
expected = {
    "vlm_pretrain_train", "vlm_sft_2a_train", "vlm_sft_2b_train", "vlm_dpo_train",
    "val/vlm_pretrain_val", "val/vlm_sft_val", "val/vlm_dpo_val",
}
assert all(counts.get(name, 0) for name in expected), counts
val_images = set()
for name in sorted(expected):
    if not name.startswith("val/"):
        continue
    with (root / f"{name}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            val_images.update(json.loads(line)["images"])

for name, count in counts.items():
    path = root / f"{name}.jsonl"
    train = name in expected and not name.startswith("val/")
    seen = 0
    sources = Counter()
    with path.open(encoding="utf-8") as handle:
        for seen, line in enumerate(handle, 1):
            if train or seen <= 32:
                record = json.loads(line)
                images = record["images"]
                if train:
                    sources[record["source"]] += 1
                if train and not val_images.isdisjoint(images):
                    raise ValueError(f"Image appears in both train and validation: {path}:{seen}")
                if seen <= 32 and any(not (root / "images" / image).is_file() for image in images):
                    raise FileNotFoundError(f"Missing prepared image at {path}:{seen}")
    if seen != count:
        raise ValueError(f"{path} contains {seen} rows; report says {count}")
    print(name, count, dict(sources) if train else "", flush=True)

holdout = json.loads((Path("dataset/benchmark_holdout/holdout_index.json")).read_text(encoding="utf-8"))
assert holdout["num_image_fingerprints"] == len(holdout["images"]) > 0
assert holdout["num_text_13grams"] == len(holdout["text_13grams"]) > 0
print("Verified final training and validation datasets", flush=True)
