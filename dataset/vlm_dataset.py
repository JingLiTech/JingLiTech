import json
import os
import random
import re
from bisect import bisect_right
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from model.model_vlm import DynamicAnyResProcessor
from .encoding import pack_tiles, prepare_turns

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 7 static length tiers: eliminates >50% padding waste while bounding torch.compile graph shapes to <=7 (P0-3)
COMPILE_LENGTH_BUCKETS: Tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048)

SYSTEM_PROMPTS = [
    "你是Jllama-Vision，一个兼具视觉感知与双语推理能力的智能助手，请提供准确、有帮助的回答。",
    "你是一个知识丰富的AI助手，请根据用户提供的图文或文本信息给出严谨回答。",
    "You are Jllama-Vision, a helpful bilingual vision-language assistant.",
    "You are a knowledgeable AI assistant. Answer the user's questions accurately and concisely.",
]


def round_to_bucket(length: int, max_length: int = 2048, buckets: Sequence[int] = COMPILE_LENGTH_BUCKETS) -> int:
    capped = min(max(1, length), max_length)
    for b in buckets:
        if b >= capped and b <= max_length:
            return b
    return max_length


def pre_processing_chat(conversations: List[Dict[str, Any]], add_system_ratio: float = 0.15) -> List[Dict[str, Any]]:
    if not conversations or any(conv.get("tools") for conv in conversations):
        return conversations
    if conversations[0].get("role") != "system" and random.random() < add_system_ratio:
        return [{"role": "system", "content": random.choice(SYSTEM_PROMPTS)}] + list(conversations)
    return list(conversations)


def post_processing_chat(
    prompt_content: str,
    empty_think_ratio: float = 0.2,
    remove_empty_think: Optional[bool] = None,
) -> str:
    if "<think>\n\n</think>\n\n" in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace("<think>\n\n</think>\n\n", "")
    return prompt_content


def assistant_markers(tokenizer):
    """Encode once per dataset using the same tokenizer as the native chat template."""
    return dict(bos_id=tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False),
                eos_id=tokenizer.encode("<|im_end|>\n", add_special_tokens=False),
                empty_think_ids=tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False))


def find_assistant_label_mask(input_ids: List[int], bos_id: List[int], eos_id: List[int], max_len: int,
                              empty_think_ids=None, last_only=False) -> List[int]:
    """Masks everything (including <|vision_start|>, <|image_pad|>, <|vision_end|>, system, user, tool, PAD)
    to -100, supervising ONLY assistant response body + <|im_end|>\n.
    """
    labels = [-100] * len(input_ids)
    bl, el = len(bos_id), len(eos_id)
    i = 0
    limit = min(len(input_ids), max_len)
    if last_only:
        i = next((j for j in range(limit - bl, -1, -1) if input_ids[j:j+bl] == bos_id), limit)
    while i < limit:
        if i + bl <= limit and input_ids[i : i + bl] == bos_id:
            start = i + bl
            if empty_think_ids and input_ids[start:start+len(empty_think_ids)] == empty_think_ids:
                start += len(empty_think_ids)
            end = start
            while end < limit:
                if end + el <= limit and input_ids[end : end + el] == eos_id:
                    break
                end += 1
            stop = min(end + el, limit) if end < limit else limit
            for j in range(start, stop):
                labels[j] = input_ids[j]
            i = stop
        else:
            i += 1
    return labels


class PackedPretrainDataset(Dataset):
    """Zero-padding uint16 memmap dataset for Stage 0A-1 (seq_len=512) and Stage 0A-2 (seq_len=1024/2048)."""

    def __init__(self, bin_path: str, max_length: int = 512, pad_token_id: int = 0):
        super().__init__()
        self.bin_path = bin_path
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        n_bytes = os.path.getsize(bin_path)
        self.num_blocks = n_bytes // (2 * max_length)
        self._mm = None

    def _get_mm(self):
        if self._mm is None:
            self._mm = np.memmap(self.bin_path, dtype=np.uint16, mode="r", shape=(self.num_blocks, self.max_length))
        return self._mm

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, index: int) -> Tuple[torch.LongTensor, torch.LongTensor]:
        arr = np.array(self._get_mm()[index], dtype=np.int64)
        input_ids = torch.from_numpy(arr)
        labels = input_ids.clone()
        if self.pad_token_id is not None:
            labels[input_ids == self.pad_token_id] = -100
        return input_ids, labels


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Length-grouped batch sampler supporting dynamic bucketed padding (P0-3) and exact sample-level resume.
    Groups nearby-length samples within mega-chunks to cut padding >50% while preserving stochasticity.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        max_tokens_per_batch: int = 0,
        mega_batch_mult: int = 50,
        shuffle: bool = True,
        seed: int = 42,
        epoch: int = 0,
        skip_samples: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.lengths = list(lengths)
        self.batch_size = max(1, int(batch_size))
        self.max_tokens_per_batch = int(max_tokens_per_batch)
        self.mega_batch_mult = max(4, int(mega_batch_mult))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = epoch
        self.skip_samples = max(0, int(skip_samples))
        self.rank = rank
        self.world_size = max(1, world_size)
        self._cached_batches: Optional[List[List[int]]] = None

    def set_epoch(self, epoch: int, skip_samples: int = 0):
        self.epoch = epoch
        self.skip_samples = max(0, int(skip_samples))
        self._cached_batches = None

    def _build_batches(self) -> List[List[int]]:
        n = len(self.lengths)
        indices = list(range(n))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)
        if self.world_size > 1:
            indices = indices[self.rank :: self.world_size]

        mega_size = self.batch_size * self.mega_batch_mult
        batches: List[List[int]] = []
        for start in range(0, len(indices), mega_size):
            pool = indices[start : start + mega_size]
            if self.shuffle:
                pool.sort(key=lambda idx: self.lengths[idx])

            cur_batch: List[int] = []
            cur_max_b = 0
            for idx in pool:
                b_len = round_to_bucket(self.lengths[idx])
                next_max = max(cur_max_b, b_len)
                exceed_bs = len(cur_batch) >= self.batch_size
                exceed_tok = (
                    self.max_tokens_per_batch > 0
                    and len(cur_batch) > 0
                    and (len(cur_batch) + 1) * next_max > self.max_tokens_per_batch
                )
                if cur_batch and (exceed_bs or exceed_tok):
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_max_b = b_len
                else:
                    cur_batch.append(idx)
                    cur_max_b = next_max
            if cur_batch:
                batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)

        if self.skip_samples > 0:
            skipped = 0
            trimmed: List[List[int]] = []
            for b in batches:
                if skipped + len(b) <= self.skip_samples:
                    skipped += len(b)
                    continue
                if skipped < self.skip_samples:
                    rem = self.skip_samples - skipped
                    trimmed.append(b[rem:])
                    skipped = self.skip_samples
                else:
                    trimmed.append(b)
            batches = trimmed
        return batches

    def __iter__(self):
        if self._cached_batches is None:
            self._cached_batches = self._build_batches()
        yield from self._cached_batches

    def __len__(self) -> int:
        if self._cached_batches is None:
            self._cached_batches = self._build_batches()
        return len(self._cached_batches)


class DynamicTileBatchSampler(Sampler[List[int]]):
    """Enforces BOTH micro-batch sample limit AND hard max_tiles_per_microbatch=12 cap (P0-8)."""

    def __init__(
        self,
        lengths: Sequence[int],
        tile_counts: Sequence[int],
        batch_size: int,
        max_tiles_per_microbatch: int = 12,
        shuffle: bool = True,
        seed: int = 42,
        epoch: int = 0,
        skip_samples: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.lengths = list(lengths)
        self.tile_counts = list(tile_counts)
        self.batch_size = max(1, int(batch_size))
        self.max_tiles_per_microbatch = max(1, int(max_tiles_per_microbatch))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = epoch
        self.skip_samples = max(0, int(skip_samples))
        self.rank = rank
        self.world_size = max(1, world_size)
        self._cached_batches: Optional[List[List[int]]] = None

    def set_epoch(self, epoch: int, skip_samples: int = 0):
        self.epoch = epoch
        self.skip_samples = max(0, int(skip_samples))
        self._cached_batches = None

    def _build_batches(self) -> List[List[int]]:
        n = len(self.lengths)
        indices = list(range(n))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)
        if self.world_size > 1:
            indices = indices[self.rank :: self.world_size]

        mega_size = self.batch_size * 40
        batches: List[List[int]] = []
        for start in range(0, len(indices), mega_size):
            pool = indices[start : start + mega_size]
            if self.shuffle:
                pool.sort(key=lambda idx: self.lengths[idx])

            cur_batch: List[int] = []
            cur_tiles = 0
            for idx in pool:
                t_i = self.tile_counts[idx]
                if t_i > self.max_tiles_per_microbatch:
                    raise ValueError(f"Sample {idx} requires {t_i} tiles, over the microbatch limit")
                if cur_batch and (
                    len(cur_batch) >= self.batch_size or (cur_tiles + t_i) > self.max_tiles_per_microbatch
                ):
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_tiles = t_i
                else:
                    cur_batch.append(idx)
                    cur_tiles += t_i
            if cur_batch:
                batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)

        if self.skip_samples > 0:
            skipped = 0
            trimmed = []
            for b in batches:
                if skipped + len(b) <= self.skip_samples:
                    skipped += len(b)
                    continue
                if skipped < self.skip_samples:
                    trimmed.append(b[self.skip_samples - skipped :])
                    skipped = self.skip_samples
                else:
                    trimmed.append(b)
            batches = trimmed
        return batches

    def __iter__(self):
        if self._cached_batches is None:
            self._cached_batches = self._build_batches()
        yield from self._cached_batches

    def __len__(self) -> int:
        if self._cached_batches is None:
            self._cached_batches = self._build_batches()
        return len(self._cached_batches)


class TextSFTDataset(Dataset):
    """Stage 0B pure-text SFT dataset returning variable-length unpadded sequences for 7-bucket dynamic padding."""

    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 2048, is_eval: bool = False):
        from datasets import load_dataset

        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_eval = is_eval
        self.pad_token_id = tokenizer.pad_token_id or 0
        self.samples = load_dataset("json", data_files=jsonl_path, split="train")
        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids
        self.approx_lengths = self._estimate_lengths()

    def _estimate_lengths(self) -> List[int]:
        if "token_length" in self.samples.column_names:
            return [min(int(x), self.max_length) for x in self.samples["token_length"]]
        lengths = []
        for convs in self.samples["conversations"]:
            char_sum = sum(len(str(m.get("content") or "")) for m in convs)
            lengths.append(min(self.max_length, max(64, int(char_sum * 0.65) + 32)))
        return lengths

    def __len__(self) -> int:
        return len(self.samples)

    def create_chat_prompt(self, conversations: List[Dict[str, Any]]) -> str:
        messages = []
        tools = None
        for msg in conversations:
            m = dict(msg)
            if m.get("role") == "system" and m.get("tools"):
                tools = json.loads(m["tools"]) if isinstance(m["tools"], str) else m["tools"]
            if m.get("tool_calls") and isinstance(m["tool_calls"], str):
                m["tool_calls"] = json.loads(m["tool_calls"])
            messages.append(m)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, tools=tools
        )

    def _find_last_bos(self, full_ids: List[int]) -> int:
        bl = len(self.bos_id)
        for i in range(len(full_ids) - bl, -1, -1):
            if full_ids[i : i + bl] == self.bos_id:
                return i
        return -1

    def _encode_one(self, sample: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        convs = sample["conversations"] if self.is_eval else pre_processing_chat(sample["conversations"])
        prompt = self.create_chat_prompt(convs)
        prompt = post_processing_chat(prompt, remove_empty_think=True if self.is_eval else None)
        full_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        input_ids = full_ids[: self.max_length]
        labels = find_assistant_label_mask(input_ids, self.bos_id, self.eos_id, self.max_length)

        if not any(l != -100 for l in labels[1:]):
            last_asst = self._find_last_bos(full_ids)
            if last_asst != -1 and last_asst + len(self.bos_id) < len(full_ids):
                max_ctx = min(last_asst, self.max_length // 2)
                start = last_asst - max_ctx
                input_ids = full_ids[start : start + self.max_length]
                labels = find_assistant_label_mask(input_ids, self.bos_id, self.eos_id, self.max_length)
        return input_ids, labels

    def __getitem__(self, index: int) -> Dict[str, Any]:
        n = len(self.samples)
        for retry in range(1 if self.is_eval else 6):
            input_ids, labels = self._encode_one(self.samples[(index + retry) % n])
            if any(l != -100 for l in labels[1:]):
                break
        return {"input_ids": input_ids, "labels": labels, "real_len": len(input_ids)}


def text_sft_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,
    max_length: int = 2048,
    use_dynamic_buckets: bool = True,
) -> Dict[str, torch.Tensor]:
    max_in_batch = max(len(item["input_ids"]) for item in batch)
    target_len = round_to_bucket(max_in_batch, max_length=max_length) if use_dynamic_buckets else max_length

    bsz = len(batch)
    input_tensor = torch.full((bsz, target_len), pad_token_id, dtype=torch.long)
    label_tensor = torch.full((bsz, target_len), -100, dtype=torch.long)
    non_pad_tokens = 0
    for i, item in enumerate(batch):
        ids = item["input_ids"][:target_len]
        lbs = item["labels"][:target_len]
        L = len(ids)
        input_tensor[i, :L] = torch.tensor(ids, dtype=torch.long)
        label_tensor[i, :L] = torch.tensor(lbs, dtype=torch.long)
        non_pad_tokens += L

    sup_tokens = int((label_tensor[:, 1:] != -100).sum().item())
    return {
        "input_ids": input_tensor,
        "labels": label_tensor,
        "processed_tokens": torch.tensor(bsz * target_len, dtype=torch.long),
        "non_pad_tokens": torch.tensor(non_pad_tokens, dtype=torch.long),
        "supervised_tokens": torch.tensor(sup_tokens, dtype=torch.long),
    }


_SOURCE_TAGS = {
    "ocr": {"ocr", "ocrbench", "ocrvqa", "textocr", "chart", "chartqa", "docvqa", "llavar",
            "table", "tableqa", "receipt", "synthdog", "screen", "screenqa"},
    "box": {"refcoco", "refcocog", "box", "boxes", "bbox", "bboxes", "ground", "grounding"},
    "cot": {"cot", "math", "mathvista", "mathvision"},
}


def category(source):
    tags = set(re.findall(r"[a-z0-9]+", source.lower()))
    return next((name for name, aliases in _SOURCE_TAGS.items() if tags & aliases), "vqa")


class VLMDataset(Dataset):
    """Index JSONL by byte offset. No Arrow schema coercion of tool calls or image lists."""
    preference = False

    def __init__(self, jsonl_path, tokenizer, image_root="dataset/images", processor=None,
                 max_length=2048, force_single_tile=False, is_eval=False, supplemental_paths=()):
        self.tokenizer = tokenizer
        self.image_root = image_root
        self.max_length = max_length
        self.force_single_tile = force_single_tile
        self.is_eval = is_eval
        self.processor = processor or DynamicAnyResProcessor()
        self.paths = (jsonl_path, *supplemental_paths)
        self.markers = assistant_markers(tokenizer)
        self.file_starts = []
        self.offsets, self.approx_lengths, self.approx_tiles = [], [], []
        for path in self.paths:
            self.file_starts.append(len(self.offsets))
            self._index_jsonl(path)
        self.primary_count = self.file_starts[1] if supplemental_paths else len(self.offsets)

    def _index_jsonl(self, path):
        start = len(self.offsets)
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                self.offsets.append(offset)
                imgs = row.get("images") or []
                n = 1 if isinstance(imgs, str) else len(imgs)
                upper = n if self.force_single_tile or n >= 3 else min(n * self.processor.max_tiles_per_image,
                                                                       self.processor.max_tiles_per_sample)
                self.approx_tiles.append(row.get("planned_tiles", upper))
                approx_length = min(self.max_length, len(line) // 3 + upper * self.processor.tokens_per_tile)
                self.approx_lengths.append(row.get("token_length", approx_length))
        if len(self.offsets) == start:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        offset = self.offsets[index]
        index = index if index >= 0 else index + len(self)
        file_index = bisect_right(self.file_starts, index) - 1
        path = self.paths[file_index]
        row_number = index - self.file_starts[file_index] + 1
        with open(path, "rb") as f:
            f.seek(offset)
            sample = json.loads(f.readline())
        paths = sample.get("images") or []
        images = []
        for image_path in [paths] if isinstance(paths, str) else paths:
            with Image.open(os.path.join(self.image_root, image_path)) as im:
                images.append(im.convert("RGB"))
        source = str(sample.get("source") or "general").lower()
        branches = [sample["chosen"], sample["rejected"]] if self.preference else [sample["conversations"]]
        ids, grids = prepare_turns(
            self.tokenizer, self.processor, branches, [im.size for im in images], self.max_length,
            self.force_single_tile, category(source) == "ocr")
        values, slots = pack_tiles(images, grids, self.processor)
        if len(slots) > self.approx_tiles[index]:
            raise ValueError(f"Stale tile count in {path} at row {row_number}. Rebuild the dataset.")
        result = dict(pixel_values=values, tile_slots=slots, source=source)
        for name, seq in zip(("chosen", "rejected"), ids):
            labels = find_assistant_label_mask(seq, max_len=self.max_length, last_only=self.preference,
                                               **self.markers)
            if not any(x != -100 for x in labels[1:]):
                raise ValueError(f"No supervision at row {row_number} in {path}")
            if not self.preference:
                return dict(result, input_ids=seq, labels=labels)
            result[name + "_ids"] = seq
            result[name + "_mask"] = [int(x != -100) for x in labels]
            result[name + "_len"] = sum(result[name + "_mask"])
        return dict(result, valid=1., is_multimodal=int(bool(images)))


class VLMDPODataset(VLMDataset):
    preference = True

    def __init__(self, jsonl_path, tokenizer, image_root="dataset/images", processor=None,
                 max_length=2048, is_eval=False):
        super().__init__(jsonl_path, tokenizer, image_root, processor, max_length, False, is_eval)


def vlm_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,
    max_length: int = 2048,
    use_dynamic_buckets: bool = True,
) -> Dict[str, Any]:
    max_in_batch = max(len(item["input_ids"]) for item in batch)
    target_len = round_to_bucket(max_in_batch, max_length=max_length) if use_dynamic_buckets else max_length

    bsz = len(batch)
    input_tensor = torch.full((bsz, target_len), pad_token_id, dtype=torch.long)
    label_tensor = torch.full((bsz, target_len), -100, dtype=torch.long)
    pv_list: List[torch.Tensor] = []
    slot_list: List[torch.LongTensor] = []
    sources: List[str] = []
    non_pad_tokens = 0

    for i, item in enumerate(batch):
        ids = item["input_ids"][:target_len]
        lbs = item["labels"][:target_len]
        L = len(ids)
        input_tensor[i, :L] = torch.tensor(ids, dtype=torch.long)
        label_tensor[i, :L] = torch.tensor(lbs, dtype=torch.long)
        non_pad_tokens += L
        if item["pixel_values"].numel() > 0:
            pv_list.append(item["pixel_values"])
            slot_list.append(item["tile_slots"])
        sources.append(item.get("source", "general"))

    if pv_list:
        pixel_values = torch.cat(pv_list, dim=0)
        tile_slots = torch.cat(slot_list, dim=0)
    else:
        pixel_values = None
        tile_slots = None

    sup_tokens = int((label_tensor[:, 1:] != -100).sum().item())
    return {
        "input_ids": input_tensor,
        "labels": label_tensor,
        "pixel_values": pixel_values,
        "tile_slots": tile_slots,
        "sources": sources,
        "num_tiles": int(pixel_values.size(0)) if pixel_values is not None else 0,
        "processed_tokens": torch.tensor(bsz * target_len, dtype=torch.long),
        "non_pad_tokens": torch.tensor(non_pad_tokens, dtype=torch.long),
        "supervised_tokens": torch.tensor(sup_tokens, dtype=torch.long),
    }


def vlm_dpo_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,
    max_length: int = 2048,
    use_dynamic_buckets: bool = True,
) -> Dict[str, Any]:
    max_len_batch = max(max(len(item["chosen_ids"]), len(item["rejected_ids"])) for item in batch)
    target_len = round_to_bucket(max_len_batch, max_length=max_length) if use_dynamic_buckets else max_length
    target_len = max(4, target_len)

    bsz = len(batch)
    ch_ids_t = torch.full((bsz, target_len), pad_token_id, dtype=torch.long)
    rj_ids_t = torch.full((bsz, target_len), pad_token_id, dtype=torch.long)
    ch_mask_t = torch.zeros((bsz, target_len), dtype=torch.long)
    rj_mask_t = torch.zeros((bsz, target_len), dtype=torch.long)

    pv_list: List[torch.Tensor] = []
    slot_list: List[torch.LongTensor] = []
    pair_tile_slices: List[Tuple[int, int]] = []
    tile_cursor = 0

    for i, item in enumerate(batch):
        c_ids = item["chosen_ids"][:target_len]
        r_ids = item["rejected_ids"][:target_len]
        c_msk = item["chosen_mask"][:target_len]
        r_msk = item["rejected_mask"][:target_len]
        ch_ids_t[i, : len(c_ids)] = torch.tensor(c_ids, dtype=torch.long)
        rj_ids_t[i, : len(r_ids)] = torch.tensor(r_ids, dtype=torch.long)
        ch_mask_t[i, : len(c_msk)] = torch.tensor(c_msk, dtype=torch.long)
        rj_mask_t[i, : len(r_msk)] = torch.tensor(r_msk, dtype=torch.long)

        k_i = int(item["pixel_values"].size(0))
        pair_tile_slices.append((tile_cursor, tile_cursor + k_i))
        if k_i > 0:
            pv_list.append(item["pixel_values"])
            slot_list.append(item["tile_slots"])
            tile_cursor += k_i

    shared_pixel_values = torch.cat(pv_list, dim=0) if pv_list else None
    shared_tile_slots = torch.cat(slot_list, dim=0) if slot_list else None

    return {
        "chosen_input_ids": ch_ids_t,
        "rejected_input_ids": rj_ids_t,
        "chosen_loss_mask": ch_mask_t,
        "rejected_loss_mask": rj_mask_t,
        "shared_pixel_values": shared_pixel_values,
        "shared_tile_slots": shared_tile_slots,
        "pair_tile_slices": pair_tile_slices,
        "chosen_len": torch.tensor([item["chosen_len"] for item in batch], dtype=torch.long),
        "rejected_len": torch.tensor([item["rejected_len"] for item in batch], dtype=torch.long),
        "valid": torch.tensor([item["valid"] for item in batch], dtype=torch.float32),
        "is_multimodal": torch.tensor([item["is_multimodal"] for item in batch], dtype=torch.long),
    }
