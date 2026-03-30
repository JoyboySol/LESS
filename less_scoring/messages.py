from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence


IGNORE_INDEX = -100


@dataclass
class RenderedExample:
    input_ids: List[int]
    labels: List[int]
    attention_mask: List[int]
    num_valid_labels: int
    rendered_text: str


def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def normalize_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for message in messages:
        role = str(message["role"])
        item: Dict[str, Any] = {
            "role": role,
            "content": _normalize_content(message.get("content", "")),
        }
        reasoning_content = message.get("reasoning_content")
        if reasoning_content is not None:
            normalized_reasoning = _normalize_content(reasoning_content)
            if normalized_reasoning:
                item["reasoning_content"] = normalized_reasoning
        normalized.append(item)
    return normalized


def _load_tokenizer_config(model_path: str | Path) -> Dict[str, Any]:
    config_path = Path(model_path) / "tokenizer_config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _manual_qwen_render(messages: Sequence[Dict[str, Any]], add_generation_prompt: bool = False) -> str:
    chunks: List[str] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        reasoning_content = message.get("reasoning_content")

        if role == "assistant" and reasoning_content:
            body = f"<think>\n{reasoning_content}\n</think>\n\n{content}"
        else:
            body = content

        chunks.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
    if add_generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def render_messages(tokenizer: Any, messages: Sequence[Dict[str, Any]], add_generation_prompt: bool = False) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception:
            pass
    return _manual_qwen_render(messages, add_generation_prompt=add_generation_prompt)


def render_and_tokenize_messages(
    tokenizer: Any,
    model_path: str | Path,
    messages: Sequence[Dict[str, Any]],
    max_length: int,
) -> RenderedExample:
    normalized = normalize_messages(messages)
    tokenizer_config = _load_tokenizer_config(model_path)
    add_special_tokens = not bool(tokenizer_config.get("chat_template"))

    full_text = render_messages(tokenizer, normalized, add_generation_prompt=False)
    encoded_full = tokenizer(
        full_text,
        add_special_tokens=add_special_tokens,
        truncation=True,
        max_length=max_length,
    )
    input_ids = list(encoded_full["input_ids"])
    attention_mask = list(encoded_full["attention_mask"])
    labels = [IGNORE_INDEX] * len(input_ids)

    for idx, message in enumerate(normalized):
        if message["role"] != "assistant":
            continue

        assistant_prompt_text = render_messages(tokenizer, normalized[:idx], add_generation_prompt=True)
        current_text = render_messages(tokenizer, normalized[: idx + 1], add_generation_prompt=False)
        assistant_prompt_ids = tokenizer(
            assistant_prompt_text,
            add_special_tokens=add_special_tokens,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        current_ids = tokenizer(
            current_text,
            add_special_tokens=add_special_tokens,
            truncation=True,
            max_length=max_length,
        )["input_ids"]

        start = min(len(assistant_prompt_ids), len(input_ids))
        end = min(len(current_ids), len(input_ids))
        for pos in range(start, end):
            labels[pos] = input_ids[pos]

    num_valid = sum(1 for value in labels if value != IGNORE_INDEX)
    return RenderedExample(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        num_valid_labels=num_valid,
        rendered_text=full_text,
    )
