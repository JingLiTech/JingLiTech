"""Three-level cross-stage image deduplication, perceptual hashing, and benchmark decontamination utilities.

Implements:
  1. Level 1: Canonical upstream image ID parsing (COCO, VG, GCC/CC3M, SAM, ChartQA, DocVQA, OCR-VQA, TextVQA)
  2. Level 2: Raw file SHA256 + decoded normalized 64x64 RGB BLAKE2b-128 digest
  3. Level 3: 64-bit Perceptual Difference Hash (dHash) with 4x16-bit LSH band indexing (Hamming distance <= 4)
  4. Union-Find image equivalence clustering + 13-gram text decontamination for C-Eval / CMMLU.
"""

import hashlib
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from PIL import Image


CANONICAL_PATTERNS = [
    (re.compile(r"(?:COCO_(?:train|val|test)\d{4}_|coco[/\\](?:train|val)\d{4}[/\\])0*(\d{1,12})\.(?:jpg|png|jpeg|webp)", re.I), "coco"),
    (re.compile(r"(?:^|[/\\])0*(\d{6,12})\.jpg$", re.I), "coco_or_id"),
    (re.compile(r"GCC_(?:train|val)_(\d{7,12})", re.I), "cc3m"),
    (re.compile(r"VG_100K(?:_2)?[/\\](\d+)\.jpg", re.I), "vg"),
    (re.compile(r"\bsa_(\d+)\.jpg", re.I), "sam"),
]


def extract_canonical_image_id(path_or_id: str, dataset_hint: str = "") -> Optional[str]:
    if not path_or_id:
        return None
    s = str(path_or_id).strip()
    for pat, prefix in CANONICAL_PATTERNS:
        m = pat.search(s)
        if m:
            tag = prefix
            if prefix == "coco_or_id":
                low = (dataset_hint + "/" + s).lower()
                if "coco" in low or "refcoco" in low or "llava_instruct" in low or "sharegpt4v" in low:
                    tag = "coco"
                else:
                    tag = f"fileid:{dataset_hint or 'unk'}"
            return f"{tag}:{m.group(1).lstrip('0') or '0'}"
    return None


def compute_bytes_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_normalized_rgb_hash(img: Image.Image) -> str:
    rgb = img.convert("RGB").resize((64, 64), resample=Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.uint8)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def compute_dhash64(img: Image.Image) -> int:
    """Computes a 64-bit horizontal gradient perceptual hash (dHash)."""
    gray = img.convert("L").resize((9, 8), resample=Image.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class PerceptualHashLSHIndex:
    """4-band x 16-bit LSH index guaranteeing 100% recall for Hamming distance <= 3
    and near-complete recall for <= 4 (by checking 4 16-bit bands + 1-bit band neighbors).
    """

    def __init__(self, max_hamming: int = 4):
        self.max_hamming = max_hamming
        self.bands: List[Dict[int, List[Tuple[int, int]]]] = [defaultdict(list) for _ in range(4)]
        self.seen_count = 0

    @staticmethod
    def _split_bands(h64: int) -> Tuple[int, int, int, int]:
        return (
            (h64 >> 48) & 0xFFFF,
            (h64 >> 32) & 0xFFFF,
            (h64 >> 16) & 0xFFFF,
            h64 & 0xFFFF,
        )

    def query_matches(self, h64: int) -> List[int]:
        parts = self._split_bands(h64)
        candidates: Set[Tuple[int, int]] = set()
        for band_idx, part in enumerate(parts):
            for entry in self.bands[band_idx].get(part, ()):
                candidates.add(entry)
            if self.max_hamming >= 4:
                # Flip 1 bit in band 0 to achieve 100% exact recall up to Hamming distance 4 (Pigeonhole Principle!)
                if band_idx == 0:
                    for bit in range(16):
                        for entry in self.bands[0].get(part ^ (1 << bit), ()):
                            candidates.add(entry)
        matched_ids = []
        for item_id, cand_h in candidates:
            if hamming_distance64(h64, cand_h) <= self.max_hamming:
                matched_ids.append(item_id)
        return matched_ids

    def insert(self, item_id: int, h64: int):
        parts = self._split_bands(h64)
        for band_idx, part in enumerate(parts):
            self.bands[band_idx][part].append((item_id, h64))
        self.seen_count += 1


class UnionFind:
    def __init__(self):
        self.parent: Dict[int, int] = {}

    def add(self, x: int):
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


class ThreeLevelImageDeduplicator:
    """Clusters cross-stage images via Canonical ID + SHA256/RGB64 + 64-bit dHash (Hamming <= 4)
    and checks against pre-registered benchmark_holdout fingerprints.
    """

    def __init__(self, max_hamming: int = 4):
        self.uf = UnionFind()
        self.canonical_map: Dict[str, int] = {}
        self.sha256_map: Dict[str, int] = {}
        self.rgb_hash_map: Dict[str, int] = {}
        self.lsh = PerceptualHashLSHIndex(max_hamming=max_hamming)

        self.holdout_canonical: Set[str] = set()
        self.holdout_sha256: Set[str] = set()
        self.holdout_rgb: Set[str] = set()
        self.holdout_lsh = PerceptualHashLSHIndex(max_hamming=max_hamming)

        self.stats = {
            "total_registered": 0,
            "holdout_blocked": 0,
            "canonical_merges": 0,
            "exact_digest_merges": 0,
            "perceptual_dhash_merges": 0,
        }

    def load_benchmark_holdout(self, holdout_records: Iterable[Dict]):
        for idx, rec in enumerate(holdout_records):
            cid = rec.get("canonical_id")
            if cid:
                self.holdout_canonical.add(cid)
            if rec.get("sha256"):
                self.holdout_sha256.add(rec["sha256"])
            if rec.get("rgb_hash"):
                self.holdout_rgb.add(rec["rgb_hash"])
            if rec.get("dhash64") is not None:
                h_int = int(rec["dhash64"], 16) if isinstance(rec["dhash64"], str) else int(rec["dhash64"])
                self.holdout_lsh.insert(idx, h_int)

    def is_contaminated_by_benchmark(
        self,
        canonical_id: Optional[str],
        sha256: str,
        rgb_hash: str,
        dhash64: int,
    ) -> bool:
        if canonical_id and canonical_id in self.holdout_canonical:
            return True
        if sha256 in self.holdout_sha256 or rgb_hash in self.holdout_rgb:
            return True
        if self.holdout_lsh.query_matches(dhash64):
            return True
        return False

    def register_image(
        self,
        node_id: int,
        img: Image.Image,
        raw_bytes: Optional[bytes] = None,
        path_or_id: str = "",
        dataset_hint: str = "",
    ) -> Tuple[bool, Dict[str, str]]:
        """Returns (is_clean_from_benchmark_holdout, fingerprint_dict)."""
        self.uf.add(node_id)
        cid = extract_canonical_image_id(path_or_id, dataset_hint=dataset_hint)
        sha = compute_bytes_sha256(raw_bytes) if raw_bytes is not None else ""
        rgb_h = compute_normalized_rgb_hash(img)
        dh64 = compute_dhash64(img)

        fp = {
            "canonical_id": cid or "",
            "sha256": sha,
            "rgb_hash": rgb_h,
            "dhash64": f"{dh64:016x}",
        }
        if self.is_contaminated_by_benchmark(cid, sha, rgb_h, dh64):
            self.stats["holdout_blocked"] += 1
            return False, fp

        self.stats["total_registered"] += 1
        if cid:
            if cid in self.canonical_map:
                if self.uf.union(node_id, self.canonical_map[cid]):
                    self.stats["canonical_merges"] += 1
            else:
                self.canonical_map[cid] = node_id

        if sha:
            if sha in self.sha256_map:
                if self.uf.union(node_id, self.sha256_map[sha]):
                    self.stats["exact_digest_merges"] += 1
            else:
                self.sha256_map[sha] = node_id

        if rgb_h in self.rgb_hash_map:
            if self.uf.union(node_id, self.rgb_hash_map[rgb_h]):
                self.stats["exact_digest_merges"] += 1
        else:
            self.rgb_hash_map[rgb_h] = node_id

        near_matches = self.lsh.query_matches(dh64)
        for prev_id in near_matches:
            if self.uf.union(node_id, prev_id):
                self.stats["perceptual_dhash_merges"] += 1
        self.lsh.insert(node_id, dh64)
        return True, fp

    def cluster_id_of(self, node_id: int) -> int:
        return self.uf.find(node_id)


def normalize_text_for_ngram(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def extract_char_ngrams(text: str, n: int = 13) -> Set[bytes]:
    norm = normalize_text_for_ngram(text)
    if len(norm) < n:
        return {hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=8).digest()} if norm else set()
    out: Set[bytes] = set()
    # Stride 2 keeps memory compact across millions of docs while catching exact benchmark questions
    for i in range(0, len(norm) - n + 1, 2):
        gram = norm[i : i + n].encode("utf-8", errors="ignore")
        out.add(hashlib.blake2b(gram, digest_size=8).digest())
    return out


def detect_text_language(text: str) -> str:
    if not text:
        return "none"
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    if cjk >= 4 and latin >= 12 and (0.15 <= cjk / max(1, cjk + latin // 4) <= 0.85):
        return "mixed"
    if cjk > max(2, latin // 5):
        return "zh"
    if latin > 0:
        return "en"
    return "other"
