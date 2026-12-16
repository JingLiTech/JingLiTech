"""Local JSONL QA scoring. Use task-specific official evaluators for leaderboard results."""
import argparse
import json
import random
import re
from pathlib import Path

import torch
from PIL import Image
from dataset.encoding import pack_tiles, prepare_turns
from dataset.vlm_dataset import assistant_markers, find_assistant_label_mask

from eval_vlm import Chat, inference_args


def normalized(text):
    return " ".join(str(text).strip().casefold().split())


def number(value):
    return float(value.removesuffix("%")) / (100 if value.endswith("%") else 1)


def score(prediction, target, metric):
    pred = normalized(prediction.split("</think>")[-1])
    truth = normalized(target)
    if metric == "relaxed":
        try:
            return float(abs(number(pred) - number(truth)) <= 0.05 * abs(number(truth)))
        except ValueError:
            pass
    if metric == "anls":
        row = list(range(len(truth) + 1))
        for i, char in enumerate(pred, 1):
            new = [i]
            for j, other in enumerate(truth, 1):
                new.append(min(new[-1]+1, row[j]+1, row[j-1]+(char != other)))
            row = new
        similarity = 1 - row[-1] / max(1, len(truth), len(pred))
        return similarity if similarity > 0.5 else 0.
    if metric == "box":
        def parse(text):
            match = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", text)
            return list(map(int, match.groups())) if match else None
        a, b = parse(pred), parse(truth)
        if not a or not b:
            return 0.
        overlap = 1
        for i in (0, 1):
            overlap *= max(0, min(a[i+2], b[i+2]) - max(a[i], b[i]))
        area = sum(max(0, x[2]-x[0]) * max(0, x[3]-x[1]) for x in (a, b))
        return float(overlap / max(area-overlap, 1) >= 0.5)
    return float(pred == truth)


def shuffle_blocks(image, rng):
    w, h = image.size
    pw, ph = max(1, w//8), max(1, h//8)
    source = image.resize((pw*8, ph*8))
    result = source.copy()
    boxes = [(x*pw, y*ph, (x+1)*pw, (y+1)*ph) for y in range(8) for x in range(8)]
    for src, dest in zip(rng.sample(boxes, len(boxes)), boxes):
        result.paste(source.crop(src), dest)
    return result.resize((w, h))


@torch.inference_mode()
def answer_nll(chat, question, answer, images, args):
    turns = [dict(role="user", content=question), dict(role="assistant", content=str(answer))]
    tok = chat.tokenizer
    sequences, grids = prepare_turns(tok, chat.processor, [turns], [im.size for im in images],
                                     args.max_seq_len, ocr=args.ocr)
    ids = sequences[0]
    labels = find_assistant_label_mask(ids, max_len=args.max_seq_len, **assistant_markers(tok))
    pixels, slots = pack_tiles(images, grids, chat.processor)
    return chat.model(input_ids=torch.tensor([ids], device=chat.device),
                      labels=torch.tensor([labels], device=chat.device),
                      pixel_values=pixels.to(chat.device), tile_slots=slots.to(chat.device)).loss.item()


def main(probe=False):
    parser = inference_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--metric", choices=["exact", "relaxed", "box", "anls"], default="exact")
    parser.add_argument("--limit", type=int, default=500 if probe else 0)
    args = parser.parse_args()
    chat = Chat(args.checkpoint, args.qwen_dir, args.device, args.lora)
    totals, n, rng = {}, 0, random.Random(42)
    with args.data_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            answers = row.get("answers", [row.get("answer")])
            if not isinstance(answers, list):
                answers = [answers]
            if not answers or answers[0] is None:
                raise ValueError("Missing answer(s)")
            images = []
            if row.get("image"):
                with Image.open(args.data_path.parent / row["image"]) as im:
                    images.append(im.convert("RGB"))
            groups = {"original": images}
            if probe:
                if not images:
                    raise ValueError("Visual reliance testing requires a real image")
                groups.update(shuffled=[shuffle_blocks(images[0], rng)],
                              blank=[Image.new("RGB", images[0].size, (128, 128, 128))])
            for name, pics in groups.items():
                answer = chat.answer([dict(role="user", content=row["question"])], pics, args.max_new_tokens,
                                     args.max_seq_len, bool(args.open_thinking), args.ocr)
                if probe and name != "shuffled":
                    nll = answer_nll(chat, row["question"], answers[0], pics, args)
                    totals[name + "_nll"] = totals.get(name + "_nll", 0.) + nll
                value = max(score(answer, target, args.metric) for target in answers)
                totals[name] = totals.get(name, 0.) + value
                print(json.dumps(dict(index=n, group=name, prediction=answer, score=value), ensure_ascii=False))
            n += 1
            if n == args.limit:
                break
    if not n:
        parser.error("No examples")
    metrics = {k: v / n for k, v in totals.items()}
    if probe:
        metrics["nll_gain"] = metrics["blank_nll"] - metrics["original_nll"]
        metrics["gain"] = metrics["original"] - max(metrics["blank"], metrics["shuffled"])
    print(json.dumps(dict(count=n, metric=args.metric, results=metrics)))


if __name__ == "__main__":
    main()
