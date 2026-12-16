"""Builds Stage 1 (VLM Pretrain), Stage 2A/2B (VLM SFT + 15% Pure-Text Replay), and Stage 3 (VLM-DPO)
datasets with:
  - Fixed P0-1 image archive mapping: LinkSoul/Chinese-LLaVA -> liuhaotian/LLaVA-CC3M-Pretrain-595K (GCC_train_*.jpg)
  - Fixed P0-2 MiniMind-V filenames: pretrain_i2t.parquet / sft_i2t.parquet (256x256 capped strictly to Stage 1 K=1)
  - Built-in real Chinese glyph document/table/receipt OCR synthesizer (SynthDog-zh style) + open OCR ingestion
  - Pre-filtering against dataset/benchmark_holdout/holdout_index.json
  - Cross-stage 3-level Union-Find image deduplication (Canonical ID + SHA256/RGB64 + 64-bit dHash <= 4)
  - Global validation cluster holdout across Stage 1, 2, and 3
  - Separate statistics for `image_text_lang`, `instruction_lang`, and raw resolution percentiles (P10/P50/P90)
  - Shared disk capacity check.
"""

import argparse
from pathlib import Path
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from model.weights import load_tokenizer, config_for, QWEN_DIR, CACHE
from dataset.encoding import prepare_turns

from dataset.vlm_dataset import assistant_markers, category, find_assistant_label_mask
from model.model_vlm import DynamicAnyResProcessor
from scripts.dedup_utils import (ThreeLevelImageDeduplicator, detect_text_language, extract_char_ngrams,
                               normalize_text_for_ngram)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NVME_CACHE = str(CACHE)


def stable_cluster_hash(cluster_key: str, salt: str = "jllama_vlm_split") -> float:
    h = hashlib.blake2b(f"{salt}:{cluster_key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") / float(1 << 64)


def check_nvme_quota(nvme_dir: str = NVME_CACHE, min_free_gib: float = 40.0):
    os.makedirs(nvme_dir, exist_ok=True)
    usage = shutil.disk_usage(nvme_dir)
    free_gib = usage.free / (1024 ** 3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"NVMe free space ({free_gib:.1f} GiB) is below safety threshold ({min_free_gib:.1f} GiB). "
            "Aborting data extraction to protect shared volume /mnt/nvme0."
        )


def save_normalized_image(
    img: Image.Image,
    dest_rel_path: str,
    images_root: str,
    max_edge_cap: int = 768,
) -> Tuple[str, Tuple[int, int], Tuple[int, int]]:
    """Validates aspect ratio, records original (W, H), resizes to max_edge <= 768 RGB JPEG(92)."""
    orig_w, orig_h = img.size
    if orig_w < 16 or orig_h < 16 or max(orig_w / orig_h, orig_h / orig_w) > 8.0:
        raise ValueError(f"Extreme or invalid dimensions: {orig_w}x{orig_h}")

    max_e = max(orig_w, orig_h)
    if max_e > max_edge_cap:
        scale = max_edge_cap / float(max_e)
        save_w = max(16, int(round(orig_w * scale)))
        save_h = max(16, int(round(orig_h * scale)))
    else:
        save_w, save_h = orig_w, orig_h

    full_dest = os.path.join(images_root, dest_rel_path)
    if not os.path.exists(full_dest):
        rgb = img.convert("RGB")
        if (save_w, save_h) != (orig_w, orig_h):
            rgb = rgb.resize((save_w, save_h), resample=Image.BICUBIC)
        os.makedirs(os.path.dirname(full_dest), exist_ok=True)
        rgb.save(full_dest, format="JPEG", quality=92, optimize=True)
    return dest_rel_path, (orig_w, orig_h), (save_w, save_h)


def find_cjk_font(size: int = 24) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",

    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    raise RuntimeError("A CJK font such as NotoSansCJK is required for synthetic Chinese OCR")


def generate_chinese_ocr_table_samples(
    count: int,
    images_root: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate Chinese table questions with known quantities and prices."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    departments = ["智能制造一部", "视觉算法研发组", "华东供应链中心", "质量检测实验室", "云原生基础架构部"]
    items_pool = ["工业相机镜头", "光纤传感器模块", "伺服驱动控制器", "边缘计算工控机", "高精度标定板", "激光测距仪"]
    statuses = ["已验收合格", "待复核", "批次抽检通过", "入库归档"]

    font_title = find_cjk_font(28)
    font_body = find_cjk_font(20)
    records = []
    for idx in range(count):
        w, h = rng.choice([(768, 576), (768, 384), (512, 768)])
        bg = (rng.randint(242, 255), rng.randint(242, 255), rng.randint(240, 252))
        img = Image.new("RGB", (w, h), color=bg)
        draw = ImageDraw.Draw(img)

        doc_no = f"JL-{20260000 + idx}"
        dept = rng.choice(departments)
        item_a, item_b = rng.sample(items_pool, 2)
        qty_a, price_a = rng.randint(2, 25), rng.randint(120, 980)
        qty_b, price_b = rng.randint(1, 15), rng.randint(200, 1500)
        total = qty_a * price_a + qty_b * price_b
        status = rng.choice(statuses)

        draw.text((32, 24), f"设备采购与质检核验单 [{doc_no}]", fill=(20, 25, 35), font=font_title)
        draw.text((32, 72), f"申请部门：{dept}    状态：{status}", fill=(45, 50, 65), font=font_body)
        draw.rectangle([(28, 112), (w - 28, 290)], outline=(90, 100, 120), width=2)
        draw.text((44, 128), f"1. {item_a} | 数量: {qty_a} 件 | 单价: {price_a} 元", fill=(25, 25, 25), font=font_body)
        draw.text((44, 178), f"2. {item_b} | 数量: {qty_b} 件 | 单价: {price_b} 元", fill=(25, 25, 25), font=font_body)
        draw.text((44, 236), f"合计总金额：{total} 元（人民币）", fill=(165, 30, 30), font=font_body)

        rel_path = f"synth_zh_ocr/doc_{idx:06d}.jpg"
        rel_saved, orig_sz, _ = save_normalized_image(img, rel_path, images_root)
        q_mode = idx % 2
        if q_mode == 0:
            convs = [
                {"role": "user", "content": "<image>\n请识别单据中的核验单编号、申请部门以及合计总金额。"},
                {
                    "role": "assistant",
                    "content": f"根据图片中的单据内容：\n- **核验单编号**：`{doc_no}`\n- **申请部门**：{dept}\n- **合计总金额**：**{total} 元**（当前状态：{status}）。",
                },
            ]
        else:
            convs = [
                {"role": "user", "content": f"<image>\n这张表里“{item_a}”和“{item_b}”一共采购了多少件？总金额如何核算？"},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\n先读取单据明细行：\n1. {item_a}：数量 {qty_a} 件，单价 {price_a} 元；\n"
                        f"2. {item_b}：数量 {qty_b} 件，单价 {price_b} 元。\n"
                        f"总件数 = {qty_a} + {qty_b} = {qty_a + qty_b} 件；"
                        f"金额核算 = {qty_a}×{price_a} + {qty_b}×{price_b} = {qty_a * price_a} + {qty_b * price_b} = {total} 元。\n</think>\n\n"
                        f"两项设备共采购了 **{qty_a + qty_b} 件**（其中{item_a} {qty_a} 件、{item_b} {qty_b} 件），合计总金额为 **{total} 元**。"
                    ),
                },
            ]
        records.append(
            {
                "stage": "stage2",
                "id": f"synth_zh_ocr_{idx:06d}",
                "source": "synth_zh_ocr_table",
                "image_text_lang": "zh",
                "images": [rel_saved],
                "orig_sizes": [list(orig_sz)],
                "conversations": convs,
            }
        )
    return records


def ingest_minimind_v_parquet(
    parquet_path: str,
    images_root: str,
    max_rows: int = 250000,
) -> List[Dict[str, Any]]:
    """Ingests jingyaogong/minimind-v_dataset/pretrain_i2t.parquet (256x256 images).
    Strictly restricted to Stage 1 (K=1) coarse object/scene pre-alignment (P0-2).
    """
    if not os.path.exists(parquet_path):
        return []
    records = []
    pf = pq.ParquetFile(parquet_path)
    idx_global = 0
    for batch in pf.iter_batches(batch_size=1024):
        rows = batch.to_pylist()
        for r in rows:
            if len(records) >= max_rows:
                return records
            im_bytes = None
            if isinstance(r.get("image"), dict):
                im_bytes = r["image"].get("bytes")
            elif isinstance(r.get("image_bytes"), (bytes, bytearray)):
                im_bytes = bytes(r["image_bytes"])
            convs = r.get("conversations")
            if isinstance(convs, str):
                convs = json.loads(convs)
            if not im_bytes or not convs:
                continue
            try:
                digest = hashlib.sha256(im_bytes).hexdigest()
                rel_p = f"minimind_v_s1/{digest[:2]}/{digest}.jpg"
                with Image.open(io.BytesIO(im_bytes)) as image:
                    rel_saved, orig_sz, _ = save_normalized_image(image, rel_p, images_root)
            except Exception:
                continue
            records.append(
                {
                    "stage": "stage1",
                    "id": f"mmv_s1_{idx_global:07d}",
                    "source": "minimind_v_pretrain_i2t",
                    "image_text_lang": "none",

                    "images": [rel_saved],
                    "orig_sizes": [list(orig_sz)],
                    "conversations": convs,
                }
            )
            idx_global += 1
    return records


def ingest_external_image_jsonl(
    ann_path: str,
    raw_image_dir: str,
    images_root: str,
    stage: str,
    source_tag: str,
    image_text_lang: str = "none",
    max_rows: int = 300000,
) -> List[Dict[str, Any]]:
    """Generic adapter for paired annotation JSON/JSONL + extracted image directory:
      - Stage 1: LinkSoul/Chinese-LLaVA-Vision-Instructions + liuhaotian/LLaVA-CC3M-Pretrain-595K (GCC_train_*.jpg) [P0-1]
      - Stage 2: LLaVA-Instruct-150K / ShareGPT4V / LLaVA-CoT-100k (Xkev/LLaVA-CoT-100k) + COCO/GQA/ChartQA images.
    """
    if not os.path.exists(ann_path) or not os.path.isdir(raw_image_dir):
        return []
    if ann_path.endswith(".json"):
        items = json.load(open(ann_path, "r", encoding="utf-8"))
    else:
        items = (json.loads(line) for line in open(ann_path, "r", encoding="utf-8") if line.strip())

    records = []
    for idx, item in enumerate(items):
        if len(records) >= max_rows:
            break
        img_field = item.get("image") or item.get("images")
        if not img_field:
            continue
        img_list = [img_field] if isinstance(img_field, str) else list(img_field)
        raw_convs = item.get("conversations") or []
        norm_convs = []
        for m in raw_convs:
            role = m.get("role") or ("user" if m.get("from") in ("human", "user") else "assistant")
            val = str(m.get("content") if m.get("content") is not None else m.get("value", ""))
            # Convert LLaVA-CoT structured XML tags into native <think>...</think>
            if "<REASONING>" in val and "<CONCLUSION>" in val:
                think_part = val.split("<CONCLUSION>")[0]
                for tag in ("<SUMMARY>", "</SUMMARY>", "<CAPTION>", "</CAPTION>", "<REASONING>", "</REASONING>"):
                    think_part = think_part.replace(tag, "").strip()
                ans_part = val.split("<CONCLUSION>")[-1].replace("</CONCLUSION>", "").strip()
                val = f"<think>\n{think_part}\n</think>\n\n{ans_part}"
            norm_convs.append({"role": role, "content": val})

        saved_rels, orig_sizes = [], []
        ok = True
        for rel_im in img_list:
            src_im = os.path.join(raw_image_dir, rel_im)
            if not os.path.exists(src_im):
                src_im_base = os.path.join(raw_image_dir, os.path.basename(rel_im))
                if os.path.exists(src_im_base):
                    src_im = src_im_base
                else:
                    ok = False
                    break
            try:
                raw = Path(src_im).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                dest_rel = f"{source_tag}/{digest[:2]}/{digest}.jpg"
                with Image.open(io.BytesIO(raw)) as image:
                    r_saved, o_sz, _ = save_normalized_image(image, dest_rel, images_root)
                saved_rels.append(r_saved)
                orig_sizes.append(list(o_sz))
            except Exception:
                ok = False
                break
        if not ok or not norm_convs:
            continue
        records.append(
            {
                "stage": stage,
                "id": str(item.get("id") or f"{source_tag}_{idx}"),
                "source": source_tag,
                "image_text_lang": image_text_lang,
                "upstream_paths": img_list,
                "images": saved_rels,
                "orig_sizes": orig_sizes,
                "conversations": norm_convs,
            }
        )
    return records


def validate_sequence_fit(record, tokenizer, processor, markers, max_seq_len, force_single_tile=False):
    dpo = "chosen" in record
    branches = [record["chosen"], record["rejected"]] if dpo else [record["conversations"]]
    sizes = record.get("image_sizes", [])
    try:
        seqs, grids = prepare_turns(tokenizer, processor, branches, sizes, max_seq_len, force_single_tile,
                                    category(record["source"]) == "ocr")
    except ValueError:
        return None
    for ids in seqs:
        mask = find_assistant_label_mask(ids, max_len=max_seq_len, last_only=dpo, **markers)
        if not any(x != -100 for x in mask[1:]):
            return None
    record["token_length"] = max(map(len, seqs))
    record["planned_tiles"] = sum(len(processor.TILE_SLOTS_MAP[g]) for g in grids)
    return record


def local_rows(path, stage, images_root):
    """Normalize local JSONL including DPO. Content-address image paths prevent basename collisions."""
    if not path.is_file():
        return
    normalized = {}
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["stage"] = stage
            row.setdefault("source", stage)
            row.setdefault("id", f"{stage}_{i}")
            paths = row.get("images") or row.get("image") or []
            if isinstance(paths, str):
                paths = [paths]
            if (stage == "stage1" and len(paths) != 1) or (stage == "stage2" and not paths):
                raise ValueError(f"{path}:{i} requires image input")
            if stage == "text" and paths:
                raise ValueError("Text replay cannot contain images")
            row["images"], row["orig_sizes"], row["upstream_paths"] = [], [], paths
            for name in paths:
                if name not in normalized:
                    raw = (path.parent / name).read_bytes()
                    digest = hashlib.sha256(raw).hexdigest()
                    rel = f"local/{digest[:2]}/{digest}.jpg"
                    with Image.open(io.BytesIO(raw)) as image:
                        _, size, _ = save_normalized_image(image, rel, images_root)
                    normalized[name] = rel, size
                rel, size = normalized[name]
                row["images"].append(rel)
                row["orig_sizes"].append(list(size))
            yield row


def compute_resolution_percentiles(sizes: List[Tuple[int, int]]) -> Dict[str, Any]:
    if not sizes:
        return {}
    min_edges = np.array([min(w, h) for w, h in sizes])
    max_edges = np.array([max(w, h) for w, h in sizes])
    return {
        "count": int(len(sizes)),
        "min_edge_p10_p50_p90": [int(np.percentile(min_edges, p)) for p in (10, 50, 90)],
        "max_edge_p10_p50_p90": [int(np.percentile(max_edges, p)) for p in (10, 50, 90)],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build cross-stage deduplicated VLM datasets for Jllama-Vision")
    parser.add_argument("--tokenizer_dir", type=str, default=str(QWEN_DIR))
    parser.add_argument("--out_dir", type=str, default=os.path.join(ROOT, "dataset"))
    parser.add_argument("--images_root", type=str, default=None)
    parser.add_argument("--raw_vlm_dir", type=str, default=os.path.join(NVME_CACHE, "raw_vlm"))
    parser.add_argument(
        "--holdout_index",
        type=str,
        default=os.path.join(ROOT, "dataset", "benchmark_holdout", "holdout_index.json"),
    )
    parser.add_argument("--text_replay_jsonl", type=str, default=None)
    parser.add_argument("--text_replay_ratio", type=float, default=0.15)
    parser.add_argument("--synth_zh_ocr_count", type=int, default=0)
    parser.add_argument("--min_free_gib", type=float, default=1.)
    parser.add_argument("--val_ratio", type=float, default=0.015)
    args = parser.parse_args(argv)
    if not (0 <= args.val_ratio < 1 and 0 <= args.text_replay_ratio < 1):
        parser.error("Ratios must be in [0, 1)")
    args.images_root = args.images_root or os.path.join(args.out_dir, "images")

    check_nvme_quota(min_free_gib=args.min_free_gib)
    os.makedirs(args.images_root, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "val"), exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer_dir)
    config_for(tokenizer, args.tokenizer_dir)
    processor = DynamicAnyResProcessor()
    markers = assistant_markers(tokenizer)

    dedup = ThreeLevelImageDeduplicator(max_hamming=4)
    text_holdout = set()
    if os.path.exists(args.holdout_index):
        with open(args.holdout_index, encoding="utf-8") as f:
            holdout_data = json.load(f)
        text_holdout = {bytes.fromhex(h) for h in holdout_data.get("text_13grams", [])}
        dedup.load_benchmark_holdout(holdout_data.get("images", []))
        print(f"[Dedup] Loaded {len(holdout_data.get('images', []))} benchmark holdout image fingerprints.")
        del holdout_data
    else:
        print("Warning: no benchmark holdout index. Public benchmark overlap is unchecked.")

    t0 = time.time()
    candidates: List[Dict[str, Any]] = []

    # 1. Stage 1 sources: MiniMind-V pretrain_i2t.parquet (256x256 K=1) + LinkSoul paired with CC3M-595K (P0-1, P0-2)
    candidates.extend(
        ingest_minimind_v_parquet(
            os.path.join(args.raw_vlm_dir, "minimind-v_dataset", "pretrain_i2t.parquet"),
            images_root=args.images_root,
            max_rows=250000,
        )
    )
    candidates.extend(
        ingest_external_image_jsonl(
            os.path.join(args.raw_vlm_dir, "Chinese-LLaVA-Vision-Instructions", "chat_translated.json"),
            os.path.join(args.raw_vlm_dir, "LLaVA-CC3M-Pretrain-595K", "images"),
            images_root=args.images_root,
            stage="stage1",
            source_tag="cc3m_595k_bilingual",
            image_text_lang="none",
            max_rows=300000,
        )
    )

    # 2. Stage 2 sources: Bilingual VQA, OCR/Charts, LLaVA-CoT (Xkev/LLaVA-CoT-100k), + Real Chinese Glyph OCR
    candidates.extend(
        ingest_external_image_jsonl(
            os.path.join(args.raw_vlm_dir, "LLaVA-Instruct-150K", "llava_v1_5_mix665k.json"),
            os.path.join(args.raw_vlm_dir, "coco_and_mix_images"),
            images_root=args.images_root,
            stage="stage2",
            source_tag="llava_instruct_mix",
            image_text_lang="en",
            max_rows=400000,
        )
    )
    candidates.extend(
        ingest_external_image_jsonl(
            os.path.join(args.raw_vlm_dir, "LLaVA-CoT-100k", "train.jsonl"),
            os.path.join(args.raw_vlm_dir, "coco_and_mix_images"),
            images_root=args.images_root,
            stage="stage2",
            source_tag="xkev_llava_cot_en",
            image_text_lang="en",
            max_rows=98600,
        )
    )
    candidates.extend(
        generate_chinese_ocr_table_samples(
            count=args.synth_zh_ocr_count,
            images_root=args.images_root,
        )
    )

    raw_dir = Path(args.raw_vlm_dir)
    for stage in ("stage1", "stage2", "dpo"):
        candidates.extend(local_rows(raw_dir / (stage + ".jsonl"), stage, args.images_root))
    if not candidates:
        parser.error(f"No input records in {raw_dir}. See docs/datasets.md")
    print("[Build] Normalized source rows", dict(Counter(rec["stage"] for rec in candidates)), flush=True)
    text_file = Path(args.text_replay_jsonl) if args.text_replay_jsonl else raw_dir / "text.jsonl"
    if args.text_replay_jsonl and not text_file.is_file():
        raise FileNotFoundError(text_file)

    # Register every image in the global 3-level Union-Find deduplicator
    clean_candidates: List[Dict[str, Any]] = []
    registered_images: Dict[str, Tuple[int, Tuple[int, int]]] = {}
    next_node_id = 1
    res_tracker: List[Tuple[int, int]] = []

    for index, rec in enumerate(candidates, 1):
        if index % 100000 == 0:
            print(f"[Build] Auditing images {index:,}/{len(candidates):,}", flush=True)
        rec["image_sizes"] = []
        if not rec["images"]:
            clean_candidates.append(rec)
            continue
        rec_nodes = []
        contaminated = False
        for idx_im, rel_im in enumerate(rec["images"]):
            if rel_im in registered_images:
                node, image_size = registered_images[rel_im]
                rec["image_sizes"].append(list(image_size))
                rec_nodes.append(node)
                continue
            full_p = os.path.join(args.images_root, rel_im)
            raw_b = Path(full_p).read_bytes()
            with Image.open(io.BytesIO(raw_b)) as image:
                image_size = image.size
                im = image.convert("RGB")
            rec["image_sizes"].append(list(image_size))
            nid = next_node_id
            next_node_id += 1
            up_hint = (rec.get("upstream_paths") or [rel_im])[min(idx_im, len(rec.get("upstream_paths") or [rel_im]) - 1)]
            is_clean, _ = dedup.register_image(nid, im, raw_bytes=raw_b, path_or_id=up_hint, dataset_hint=rec["source"])
            if not is_clean:
                contaminated = True
                break
            registered_images[rel_im] = nid, image_size
            rec_nodes.append(nid)
            if idx_im < len(rec.get("orig_sizes", [])):
                res_tracker.append((rec["orig_sizes"][idx_im][0], rec["orig_sizes"][idx_im][1]))
        if not contaminated and rec_nodes:
            # Link multi-image samples into the same cluster so none of their images leak across train/val
            for extra_n in rec_nodes[1:]:
                dedup.uf.union(rec_nodes[0], extra_n)
            rec["_primary_node"] = rec_nodes[0]
            clean_candidates.append(rec)

    # Assign every cluster a stable content-derived key, independent of enumeration order.
    cluster_keys = {}
    for path, (node, _) in registered_images.items():
        cid = dedup.cluster_id_of(node)
        cluster_keys[cid] = min(path, cluster_keys.get(cid, path))

    groups = {k: [] for k in ("s1", "v1", "s2", "s2b", "v2", "dpo", "vdpo", "replay", "vtext")}
    dropped_seq = text_blocked = 0
    inst_lang_counter, img_txt_lang_counter = Counter(), Counter()
    global_val_clusters = set()

    def process(rec):
        nonlocal dropped_seq, text_blocked
        stage = rec.pop("stage")
        turns = rec["chosen"] if stage == "dpo" else rec["conversations"]
        first_u = next((str(m.get("content") or "") for m in turns if m.get("role") == "user"), "")
        if rec["images"]:
            key = cluster_keys[dedup.cluster_id_of(rec.pop("_primary_node"))]
        else:
            if text_holdout:
                for turn in turns:
                    prompt = normalize_text_for_ngram(turn.get("content"))
                    if (turn.get("role") == "user" and len(prompt) >= 16
                            and extract_char_ngrams(prompt).issubset(text_holdout)):
                        text_blocked += 1
                        return
            key = "text/" + "".join(first_u.lower().split())
        is_val = stable_cluster_hash(key) < args.val_ratio
        if is_val and rec["images"]:
            global_val_clusters.add(key)
        rec.pop("upstream_paths", None)
        rec.pop("orig_sizes", None)
        if validate_sequence_fit(rec, tokenizer, processor, markers,
                                 640 if stage == "stage1" else 2048, stage == "stage1") is None:
            dropped_seq += 1
            return
        rec["instruction_lang"] = detect_text_language(first_u.replace("<image>", ""))
        inst_lang_counter[rec["instruction_lang"]] += 1
        img_txt_lang_counter[rec.get("image_text_lang", "unknown")] += 1
        group = {"stage1": ("s1", "v1"), "stage2": ("s2", "v2"),
                 "dpo": ("dpo", "vdpo"), "text": ("replay", "vtext")}[stage][is_val]
        if not is_val or len(groups[group]) < (3000 if stage == "text" else 2000):
            groups[group].append(rec)
        if group == "s2" and (category(rec["source"]) in {"ocr", "box"}
                              or any("<|box_start|>" in (m.get("content") or "") for m in turns)):
            groups["s2b"].append(rec)

    for index, rec in enumerate(clean_candidates, 1):
        if index % 100000 == 0:
            print(f"[Build] Validating sequences {index:,}/{len(clean_candidates):,}", flush=True)
        process(rec)
    target = lambda n: round(n * args.text_replay_ratio / (1 - args.text_replay_ratio))
    requested = target(len(groups["s2"]))
    if requested:
        for rec in local_rows(text_file, "text", args.images_root):
            process(rec)
            if len(groups["replay"]) >= requested:
                break
    rng = random.Random(42)
    if not groups["s2b"] and groups["s2"]:
        print("Warning: no OCR/grounding data. Using Stage 2A images for Stage 2B.")
        groups["s2b"] = groups["s2"].copy()
    for k in ("s2", "s2b"):
        groups[k].extend(groups["replay"][:target(len(groups[k]))])
    for k in ("s1", "s2", "s2b", "dpo"):
        rng.shuffle(groups[k])
    groups["tune"] = groups["dpo"][:5000]
    outputs = dict(s1="vlm_pretrain_train", v1="val/vlm_pretrain_val", s2="vlm_sft_2a_train",
                   s2b="vlm_sft_2b_train", v2="val/vlm_sft_val", vtext="val/llm_sft_val",
                   dpo="vlm_dpo_train", vdpo="val/vlm_dpo_val", tune="vlm_dpo_tune_5k")
    if not any(groups[k] for k in ("s1", "s2", "dpo")):
        raise ValueError("No training samples survived validation. Check input images, prompts and val_ratio.")
    for k, stem in outputs.items():
        path = Path(args.out_dir) / (stem + ".jsonl")
        with open(str(path) + ".part", "w", encoding="utf-8") as f:
            for row in groups[k]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(str(path) + ".part", path)

    report = dict(elapsed_sec=round(time.time()-t0, 1), deduplication=dedup.stats, text_holdout_blocked=text_blocked,
                  global_val_image_clusters=len(global_val_clusters), dropped_invalid_or_overlong=dropped_seq,
                  counts={stem: len(groups[k]) for k, stem in outputs.items()},
                  replay=len(groups["replay"]), instruction_lang_distribution=dict(inst_lang_counter),
                  image_text_lang_distribution=dict(img_txt_lang_counter),
                  raw_resolution_percentiles=compute_resolution_percentiles(res_tracker))
    path = Path(args.out_dir) / "val/build_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Build report", path, report["counts"])


if __name__ == "__main__":
    main()
