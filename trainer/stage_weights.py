"""One checkpoint selection rule for trainers, launchers, evaluation and export."""
import json
import os
import sys
import warnings
from pathlib import Path


def signature(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns] if stat.st_size else None


def record_selection(last, best_signature=None, *, completed=False):
    path = last.with_suffix(".selection.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"last": signature(last) if completed else None,
                               "best": best_signature}), encoding="utf-8")
    os.replace(tmp, path)


def select_weights(directory, prefix, hidden_size=1024):
    last = Path(directory) / f"{prefix}_{hidden_size}.pth"
    best = Path(directory) / f"{prefix}_best_{hidden_size}.pth"
    record = last.with_suffix(".selection.json")
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if not saved["last"] or saved["last"] != signature(last):
            raise ValueError(f"Incomplete stage or changed output: {last}. Specify a checkpoint explicitly.")
        if saved["best"] and saved["best"] == signature(best):
            return best
        if saved["best"] or best.exists():
            warnings.warn(f"Ignoring missing or unrelated best weights for {last.name}. Using final weights.")
    elif best.is_file():
        if not last.exists():
            warnings.warn(f"Legacy best weights without a selection record: {best}")
            return best
        warnings.warn(f"Unverified best weights: {best}. Using {last} instead.")
    return last


if __name__ == "__main__":
    selected = select_weights(*sys.argv[1:])
    if not selected.is_file():
        raise SystemExit(f"Missing stage weights: {selected}")
    print(selected)
