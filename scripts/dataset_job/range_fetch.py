"""Resume a large Hugging Face file with independent verified HTTP ranges."""
import concurrent.futures
import csv
import hashlib
import os
import pathlib
import subprocess
import sys
import time

BLOCK_SIZE = int(os.getenv("JLLAMA_RANGE_MIB", "64")) * 1024**2

def fetch_chunk(url, start, end, directory):
    chunk = directory / f"{start}.chunk"
    size = end - start
    for attempt in range(8):
        done = chunk.stat().st_size if chunk.exists() else 0
        if done == size:
            return chunk
        offset = start + done
        transfer = chunk.with_suffix(".tmp")
        max_size = end - offset
        result = subprocess.run([
            "curl", "-fsSL", "--http1.1", "--connect-timeout", "12", "--max-time", "130",
            "--max-filesize", str(max_size), "--speed-time", "25", "--speed-limit", "32768",
            "--range", f"{offset}-{end - 1}", "--output", str(transfer), "--write-out", "%{http_code}",
            f"{url}?download=true&part={offset}&nonce={time.time_ns()}",
        ], stdout=subprocess.PIPE, text=True)
        if result.stdout == "206" and transfer.is_file() and transfer.stat().st_size <= max_size:
            with chunk.open("ab") as target, transfer.open("rb") as source:
                while block := source.read(4 * 1024**2):
                    target.write(block)
        transfer.unlink(missing_ok=True)
        if chunk.exists() and chunk.stat().st_size == size:
            return chunk
        time.sleep(min(attempt + 1, 4))
    raise RuntimeError(f"Range failed {start}–{end}")

def main():
    manifest, name, concurrency = sys.argv[1:]
    with open(manifest, newline="") as src:
        row = next((r for r in csv.reader(src, delimiter="\t") if r[0] == name), None)
    path, size, expected, url = row
    path, size = pathlib.Path(path), int(size)
    if path.exists() and path.stat().st_size == size:
        print("READY", path, flush=True)
        return
    partial = pathlib.Path(f"{path}.part")
    directory = pathlib.Path(f"{path}.ranges")
    directory.mkdir(parents=True, exist_ok=True)
    start_file = directory / "start"
    if start_file.exists():
        start = int(start_file.read_text())
    else:
        start = partial.stat().st_size if partial.exists() else 0
        start_file.write_text(str(start))
    spans = [(begin, min(begin + BLOCK_SIZE, size)) for begin in range(start, size, BLOCK_SIZE)]
    print("RESUME", path, start, len(spans), flush=True)
    with concurrent.futures.ThreadPoolExecutor(int(concurrency)) as pool:
        work = {pool.submit(fetch_chunk, url, begin, end, directory): begin for begin, end in spans}
        for future in concurrent.futures.as_completed(work):
            print("RANGE", path, future.result().name, flush=True)
    combined = pathlib.Path(f"{path}.assembling")
    digest = hashlib.sha256()
    with combined.open("wb") as dst:
        pieces = ([(partial, start)] if start else []) + [(directory / f"{begin}.chunk", end - begin)
                                                                for begin, end in spans]
        for item, remaining in pieces:
            with item.open("rb") as source:
                while remaining:
                    block = source.read(min(4 * 1024**2, remaining))
                    if not block:
                        raise RuntimeError(f"Short source range: {item}")
                    digest.update(block)
                    dst.write(block)
                    remaining -= len(block)
    if combined.stat().st_size != size or (expected != "-" and digest.hexdigest() != expected):
        raise RuntimeError(f"Size or SHA-256 mismatch for {path}")
    combined.replace(path)
    partial.unlink(missing_ok=True)
    for item in directory.iterdir():
        item.unlink()
    directory.rmdir()
    print("READY", path, flush=True)

if __name__ == "__main__":
    main()
