"""Qwen3-native chat rendering shared by the data builder, trainers and inference."""
import json

import torch

from model.weights import IM_TOKENS


def chat_ids(tokenizer, messages, generation=False, thinking=False):
    messages = [dict(m) for m in messages]
    tools = messages[0].get("tools") if messages else None
    if isinstance(tools, str):
        tools = json.loads(tools) if tools else None
    for m in messages:
        if isinstance(m.get("tool_calls"), str):
            m["tool_calls"] = json.loads(m["tool_calls"]) if m["tool_calls"] else None
        if not m.get("reasoning_content"):
            m.pop("reasoning_content", None)
    return tokenizer.apply_chat_template(messages, tokenize=True, tools=tools,
                                         add_generation_prompt=generation, enable_thinking=thinking)


def normalize_images(messages, image_count):
    messages = [dict(m) for m in messages]
    users = [m for m in messages if m["role"] == "user"]
    if not users:
        raise ValueError("Missing user turn")
    count = 0
    for m in messages:
        content = m.get("content") or ""
        if any(t in content for t in (*IM_TOKENS, "<|im_start|>", "<|im_end|>")):
            raise ValueError("Reserved control token in raw conversation")
        if "<image>" in content and m["role"] != "user":
            raise ValueError("Only user turns may supply images")
        count += content.count("<image>")
    if count == 0 and image_count:
        users[0]["content"] = "<image>\n" * image_count + users[0]["content"]
    elif count != image_count:
        raise ValueError(f"Expected {image_count} image markers, got {count}")
    return messages


def expand_images(messages, grids, processor):
    blocks = iter(IM_TOKENS[0] + IM_TOKENS[2] * (processor.tokens_per_tile * len(processor.TILE_SLOTS_MAP[g]))
                  + IM_TOKENS[1] for g in grids)
    result = []
    for message in messages:
        content = message.get("content") or ""
        while "<image>" in content:
            content = content.replace("<image>", next(blocks), 1)
        result.append(dict(message, content=content))
    return result


def prepare_turns(tokenizer, processor, conversations, sizes, max_length, force_single=False,
                  ocr=False, generation=False, thinking=False, max_new_tokens=0):
    """Render all branches with one image plan. Never truncate a conversation or a visual span."""
    branches = [normalize_images(turns, len(sizes)) for turns in conversations]
    if not generation:
        if any(b[-1]["role"] != "assistant" or not (b[-1].get("content") or b[-1].get("tool_calls"))
               for b in branches):
            raise ValueError("Missing final assistant answer")
        if any(b[:-1] != branches[0][:-1] for b in branches):
            raise ValueError("DPO chosen/rejected must have identical prompts")
    bare = [[dict(m, content=(m.get("content") or "").replace("<image>", "")) for m in b] for b in branches]
    prompt = bare[0] if generation else bare[0][:-1]
    prompt_len = len(chat_ids(tokenizer, prompt, True, thinking))
    answer_len = max_new_tokens if generation else max(
        0, max(len(chat_ids(tokenizer, b)) for b in bare) - prompt_len)
    grids = processor.plan_sample_grids(sizes, prompt_len, max_length, ocr, force_single, answer_len)
    for attempt in range(2):
        sequences = [chat_ids(tokenizer, expand_images(b, grids, processor), generation, thinking) for b in branches]
        if max(map(len, sequences)) + max_new_tokens <= max_length:
            break
        if attempt or all(g == (1, 1) for g in grids):
            raise ValueError(f"Sequence exceeds {max_length} tokens")
        grids = [(1, 1)] * len(sizes)
    expected = sum(len(processor.TILE_SLOTS_MAP[g]) for g in grids) * processor.tokens_per_tile
    pad_id = tokenizer.convert_tokens_to_ids(IM_TOKENS[2])
    if any(ids.count(pad_id) != expected for ids in sequences):
        raise ValueError("Image token count mismatch in rendered chat")
    if len(sequences) == 2 and sequences[0] == sequences[1]:
        raise ValueError("Identical DPO responses")
    return sequences, grids


def pack_tiles(images, grids, processor):
    if not images:
        return torch.empty(0, 3, processor.image_size, processor.image_size), torch.empty(0, dtype=torch.long)
    values, slots = zip(*(processor.process_image_with_grid(im, g) for im, g in zip(images, grids, strict=True)))
    return torch.cat(values), torch.cat(slots)
