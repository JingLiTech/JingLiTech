"""Tiny deterministic fixtures for integration checks, kept separate from the real dataset."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw
from model.weights import CACHE


def make_demo(directory, n=8):
    directory.mkdir(parents=True, exist_ok=True)
    data = {key: [] for key in ("stage1", "stage2", "dpo", "text")}
    for i in range(n):
        image = Image.new("RGB", (128, 128), "white")
        draw = ImageDraw.Draw(image)
        x, y = 8 + (i % 4) * 26, 8 + (i // 4) * 38
        color = ("red", "blue")[i % 2]
        draw.rectangle((x, y, x+24, y+24), fill=color)
        path = f"{i}.png"
        image.save(directory / path)
        prompt = dict(role="user", content="<image>\nWhat color is the square?")
        response = dict(role="assistant", content=f"The square is {color}.")
        sample = dict(images=[path], id=str(i), source="demo")
        data["stage1"].append(dict(sample, conversations=[prompt, response]))
        data["stage2"].append(dict(sample, conversations=[prompt, response], source="demo_box"))
        data["dpo"].append(dict(sample, chosen=[prompt, response],
                                rejected=[prompt, dict(role="assistant", content="It is yellow.")]))
        data["text"].append(dict(conversations=[dict(role="user", content=f"{i} + 1 = ?"),
                                                dict(role="assistant", content=str(i+1))]))
    for name, rows in data.items():
        (directory / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CACHE / "demo/raw")
    make_demo(parser.parse_args().directory)
