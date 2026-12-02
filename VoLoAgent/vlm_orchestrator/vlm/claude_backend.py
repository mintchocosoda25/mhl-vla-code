"""Claude backend for the orchestrator's VLM calls (local addition, not part of upstream VoLoAgent).

Used when ``--vlm-model`` starts with ``claude``.  The rest of the orchestrator builds OpenAI-style
message content (text parts + ``image_url`` data URIs); this module converts that to the Anthropic
Messages format and calls the official SDK.  Credentials come from the environment
(``ANTHROPIC_API_KEY``), never from the command line.
"""

from __future__ import annotations

import logging
import os

import anthropic

logger = logging.getLogger(__name__)
_client: anthropic.Anthropic | None = None
EFFORT = os.environ.get("VOLO_CLAUDE_EFFORT", "low")   # the robot waits while the model answers


def is_claude(model: str) -> bool:
    return str(model).startswith("claude")


def _to_blocks(user_content) -> list[dict]:
    if isinstance(user_content, str):
        return [{"type": "text", "text": user_content}]
    blocks = []
    for part in user_content:
        if part.get("type") == "text":
            blocks.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            url = part["image_url"]["url"]
            if url.startswith("data:"):
                head, data = url.split(",", 1)
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": head[5:].split(";")[0], "data": data}})
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
    return blocks


def claude_chat(model: str, system_prompt: str, user_content, max_tokens: int = 4000) -> str:
    """One question -> the text of the answer.  Thinking is always on for current models, so leave room for it."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    response = _client.beta.messages.create(
        model=model,
        max_tokens=max(int(max_tokens), 4000),
        system=system_prompt,
        messages=[{"role": "user", "content": _to_blocks(user_content)}],
        output_config={"effort": EFFORT},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                      # a safety-classifier decline is re-run on a fallback model instead of failing
    )
    if response.stop_reason == "refusal":
        logger.warning(f"Claude declined the request: {getattr(response, 'stop_details', None)}")
        return ""
    if response.stop_reason == "max_tokens":
        logger.warning("Claude answer cut off by max_tokens")
    return "".join(b.text for b in response.content if b.type == "text").strip()
