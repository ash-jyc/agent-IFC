"""Serialize the pinned Qwen main-agent prompt without an implicit system turn."""
from __future__ import annotations

from typing import Any


def main_token_ids(tokenizer: Any, messages: list[dict]) -> list[int]:
    if not messages or any(m["role"] not in {"user", "assistant", "tool"} for m in messages):
        raise ValueError("Main-agent messages must contain only user/assistant/tool turns")
    # Qwen inserts its own system message when the first message is a user turn.
    # Render an explicit empty header, then remove that header before tokenizing.
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": ""}, *messages],
        tokenize=False, add_generation_prompt=True,
    )
    empty_header = "<|im_start|>system\n<|im_end|>\n"
    if not rendered.startswith(empty_header):
        raise ValueError("Pinned Qwen template no longer has the expected empty system header")
    return tokenizer.encode(rendered[len(empty_header):], add_special_tokens=False)
