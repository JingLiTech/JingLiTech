"""Download pinned archives and Parquet shards with resumable, checked transfers."""
import csv
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read_manifest(path):
    with path.open(newline="") as handle:
        return [(name, int(size), digest, url) for name, size, digest, url in csv.reader(handle, delimiter="\t")]


def downloaded(path, size):
    return path.is_file() and path.stat().st_size == size


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha256(handle)


def _sha256(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(4 * 1024**2), b""):
        digest.update(block)
    return digest.hexdigest()


def fetch(root, manifest, entry):
    name, expected_size, expected_hash, url = entry
    path = root / name
    if downloaded(path, expected_size):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} ({expected_size:,} bytes)", flush=True)
    if expected_size >= 2 * 1024**3:
        subprocess.run([sys.executable, str(HERE / "range_fetch.py"), str(manifest), name, "4"],
                       cwd=root, check=True)
        return
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, 9):
        if not downloaded(partial, expected_size):
            result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "300",
                                     "--speed-time", "40", "--speed-limit", "1024", "--continue-at", "-",
                                     "--output", str(partial), f"{url}?download=true&retry={time.time_ns()}"],
                                    stdin=subprocess.DEVNULL)
            if result.returncode == 33:
                partial.unlink(missing_ok=True)
        if downloaded(partial, expected_size):
            if expected_hash != "-" and sha256(partial) != expected_hash:
                partial.unlink()
                print(f"Retrying after a checksum mismatch for {name}", flush=True)
            else:
                partial.replace(path)
                print(f"Ready {name}", flush=True)
                return
        time.sleep(min(attempt, 5))
    raise RuntimeError(f"Incomplete download: {name}. Rerun to resume.")


def download(root, manifest, skip=()):
    entries = read_manifest(manifest)
    selected = [entry for entry in entries if entry[0] not in skip]
    pending = [entry for entry in selected if not downloaded(root / entry[0], entry[1])]
    print(f"{manifest.name}: {len(selected) - len(pending)}/{len(selected)} files ready", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(fetch, root, manifest, entry) for entry in pending]
        for job in as_completed(jobs):
            job.result()
    print(f"{manifest.name}: {len(selected)} files ready", flush=True)
