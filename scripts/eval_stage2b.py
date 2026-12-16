"""Freeze an evaluation sample and compare two checkpoints on Stage 2B tasks."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata


PER_GROUP = 200
GROUPS = ("japanese_ocr", "defect_positive", "defect_free")
SEED = 42
IOU_THRESHOLD = 0.5
NO_DEFECT = "未见瑕疵。"
BOX_START = "<|box_start|>"
BOX_END = "<|box_end|>"
COORDINATES = r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"
TAGGED_BOX = re.compile(re.escape(BOX_START) + r"\s*" + COORDINATES + r"\s*" + re.escape(BOX_END))
MAX_SEQ_LEN = 3072
OCR_MAX_NEW_TOKENS = 2048
FABRIC_MAX_NEW_TOKENS = 512


def answer_text(text):
    return unicodedata.normalize("NFC", text.rsplit("</think>", 1)[-1].strip())


def edit_distance(a, b):
    if len(b) > len(a):
        a, b = b, a
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def parse_boxes(text):
    boxes = []
    invalid = 0
    for match in TAGGED_BOX.finditer(text):
        x1, y1, x2, y2 = map(int, match.groups())
        if 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000:
            boxes.append((x1, y1, x2, y2))
        else:
            invalid += 1
    unmatched = TAGGED_BOX.sub("", text)
    invalid += max(unmatched.count(BOX_START), unmatched.count(BOX_END), len(re.findall(COORDINATES, unmatched)))
    return boxes, invalid


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def matched_boxes(predicted, target):
    neighbors = [[j for j, b in enumerate(target) if iou(a, b) >= IOU_THRESHOLD] for a in predicted]
    owners = {}

    def assign(index, visited):
        for j in neighbors[index]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owners or assign(owners[j], visited):
                owners[j] = index
                return True
        return False

    return sum(assign(i, set()) for i in range(len(predicted)))


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def validate_manifest(rows, images_root):
    counts = Counter(row["group"] for row in rows)
    if counts != dict.fromkeys(GROUPS, PER_GROUP):
        raise ValueError(f"Expected {PER_GROUP} samples per group, found {dict(counts)}")
    for field in ("id", "image"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Repeated {field} in the evaluation sample")
    for row in rows:
        if not (images_root / row["image"]).is_file():
            raise FileNotFoundError(images_root / row["image"])


def sample_rows(path):
    groups = {group: [] for group in GROUPS}
    ids = set()
    for row in read_jsonl(path):
        if row["id"] in ids:
            raise ValueError(f"Repeated validation ID: {row['id']}")
        ids.add(row["id"])
        image, = row["images"]
        user, assistant = row["conversations"]
        reference = answer_text(assistant["content"])
        if row["source"] == "synth_jdoc_ja_ocr" and reference:
            group = "japanese_ocr"
        elif row["source"] == "lusitano_v2_defect_box":
            if reference == NO_DEFECT:
                group = "defect_free"
            else:
                boxes, invalid = parse_boxes(reference)
                if not boxes or invalid:
                    raise ValueError(f"Invalid fabric annotation: {row['id']}")
                group = "defect_positive"
        else:
            raise ValueError(f"Unexpected validation sample: {row['id']}")
        groups[group].append(dict(id=row["id"], group=group, image=image,
                                  question=user["content"], reference=reference))

    def rank(row):
        return hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest()

    return [row for group in GROUPS for row in sorted(groups[group], key=rank)[:PER_GROUP]]


def prepare_sample(source, manifest, images_root):
    rows = sample_rows(source)
    validate_manifest(rows, images_root)
    content = jsonl(rows)
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing sample differs: {manifest}. Use a new manifest path to resample.")
    else:
        write_text(manifest, content)
    print(f"{manifest}: {len(rows)} samples, SHA-256 {hashlib.sha256(content.encode()).hexdigest()}")


def score_prediction(row, answer):
    prediction = answer_text(answer)
    if row["group"] == "japanese_ocr":
        reference = row["reference"]
        return dict(edits=edit_distance(prediction, reference), reference_chars=len(reference))
    boxes, invalid = parse_boxes(prediction)
    if row["group"] == "defect_free":
        return dict(false_alarm=bool(boxes or invalid), exact_no_defect=prediction == NO_DEFECT,
                    invalid_boxes=invalid)
    reference, invalid_reference = parse_boxes(row["reference"])
    if not reference or invalid_reference:
        raise ValueError(f"Invalid positive reference: {row['id']}")
    tp = matched_boxes(boxes, reference)
    return dict(tp=tp, fp=len(boxes) + invalid - tp, fn=len(reference) - tp,
                reference_boxes=len(reference), invalid_boxes=invalid)


def summarize(results):
    ocr = [row["score"] for row in results if row["group"] == "japanese_ocr"]
    positive = [row["score"] for row in results if row["group"] == "defect_positive"]
    negative = [row["score"] for row in results if row["group"] == "defect_free"]

    def localization(scores):
        tp, fp, fn = (sum(row[key] for row in scores) for key in ("tp", "fp", "fn"))
        return dict(images=len(scores), tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                    recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                    invalid_boxes=sum(row["invalid_boxes"] for row in scores))

    edits = sum(row["edits"] for row in ocr)
    chars = sum(row["reference_chars"] for row in ocr)
    false_alarms = sum(row["false_alarm"] for row in negative)
    return dict(japanese_ocr=dict(images=len(ocr), edits=edits, reference_chars=chars, cer=edits / chars),
                fabric_localization=localization(positive),
                fabric_multi_box=localization([row for row in positive if row["reference_boxes"] > 1]),
                fabric_defect_free=dict(images=len(negative), false_alarms=false_alarms,
                                        false_alarm_rate=false_alarms / len(negative),
                                        exact_no_defect_rate=sum(row["exact_no_defect"] for row in negative) / len(negative)))


def evaluate_checkpoint(checkpoint, rows, images_root, args):
    from PIL import Image
    from eval_vlm import Chat

    model_opts = {"qwen_dir": args.qwen_dir} if args.qwen_dir else {}
    chat = Chat(checkpoint=checkpoint, device=args.device, **model_opts)
    results = []
    for row in rows:
        with Image.open(images_root / row["image"]) as im:
            image = im.convert("RGB")
        ocr = row["group"] == "japanese_ocr"
        turns = [dict(role="user", content=row["question"])]
        prediction = chat.answer(turns, [image], OCR_MAX_NEW_TOKENS if ocr else FABRIC_MAX_NEW_TOKENS,
                                 MAX_SEQ_LEN, ocr=ocr)
        results.append(dict(row, prediction=prediction, score=score_prediction(row, prediction)))
        if len(results) % 50 == 0:
            print(f"{checkpoint.name}: {len(results)}/{len(rows)}", file=sys.stderr, flush=True)
    return results


def compare(args, manifest, images_root):
    checkpoints = {"best": args.best, "last": args.last}
    for path in checkpoints.values():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    manifest_bytes = manifest.read_bytes()
    rows = [json.loads(line) for line in manifest_bytes.splitlines() if line.strip()]
    validate_manifest(rows, images_root)
    report = dict(manifest=str(manifest), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  iou_threshold=IOU_THRESHOLD, max_seq_len=MAX_SEQ_LEN,
                  ocr_max_new_tokens=OCR_MAX_NEW_TOKENS, fabric_max_new_tokens=FABRIC_MAX_NEW_TOKENS)
    predictions = {}
    for name, checkpoint in checkpoints.items():
        predictions[name] = evaluate_checkpoint(checkpoint, rows, images_root, args)
        report[name] = dict(checkpoint=str(checkpoint.resolve()), **summarize(predictions[name]))
    for name, results in predictions.items():
        write_text(args.output_dir / f"{name}.jsonl", jsonl(results))
    content = json.dumps(report, ensure_ascii=False, indent=2)
    write_text(args.output_dir / "comparison.json", content + "\n")
    print(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data-dir", type=Path, default=Path(os.getenv("DATASET_DIR") or "dataset"))
    shared.add_argument("--manifest", type=Path)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("sample", parents=[shared], help="freeze 200 validation examples per group")
    comparison = commands.add_parser("compare", parents=[shared], help="evaluate both checkpoint files")
    output = Path(os.getenv("OUTPUT_DIR") or "out")
    comparison.add_argument("--best", type=Path, default=output / "vlm_sft_2b_best_1024.pth")
    comparison.add_argument("--last", type=Path, default=output / "vlm_sft_2b_1024.pth")
    comparison.add_argument("--output-dir", type=Path, default=Path("logs/stage2b-eval"))
    comparison.add_argument("--qwen-dir", type=Path)
    comparison.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command is None:
        parser.error("Choose sample or compare.")
    images = args.data_dir / "images"
    specialized = args.data_dir / "stage2b_specialized"
    manifest = args.manifest or args.data_dir / "stage2b_eval_600.jsonl"
    if args.command == "sample":
        prepare_sample(specialized / "val.jsonl", manifest, images)
    else:
        compare(args, manifest, images)


if __name__ == "__main__":
    main()
