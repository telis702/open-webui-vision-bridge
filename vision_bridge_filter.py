"""
Open WebUI Pipeline Filter: Multimodal Vision Bridge (Qwen2.5-VL -> Qwen 2.5 32B)
--------------------------------------------------------------------------------
Lets a text-only reasoning model (e.g., qwen2.5:32b) seamlessly understand
screenshots, tables, invoices, and code images in a single Open WebUI chat window
by routing image attachments through a lightweight local vision model
(e.g., qwen2.5vl:latest) over Ollama inside a private 152-FZ / on-premise perimeter.

Author: Damir Yantynov (https://damir-it.ru/about)
License: MIT
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, Optional

import requests
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def downscale_image_data_url(data_url: str, max_side: int = 1600, jpeg_quality: int = 86) -> str:
    """Decode a data:image/...;base64,... URL, resize oversized 4K/5K screenshots, and return raw base64."""
    if "," in data_url:
        _, b64_payload = data_url.split(",", 1)
    else:
        b64_payload = data_url

    raw_bytes = base64.b64decode(b64_payload)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_images_from_message(message: dict[str, Any]) -> tuple[list[str], str]:
    """Return (image_data_urls, combined_text) from an OpenAI-style Open WebUI message."""
    content = message.get("content")
    if isinstance(content, str):
        return [], content
    if not isinstance(content, list):
        return [], ""

    images: list[str] = []
    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        p_type = part.get("type")
        if p_type == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif p_type == "image_url":
            url_obj = part.get("image_url") or {}
            url = url_obj.get("url") if isinstance(url_obj, dict) else str(url_obj)
            if url:
                images.append(url)
    return images, "\n".join(texts).strip()


class Filter:
    """Open WebUI Filter that converts image_url blocks into structured <vision_ocr> context."""

    class Valves(BaseModel):
        ollama_base_url: str = Field(
            default="http://ollama:11434",
            description="Internal Ollama base URL reachable from Open WebUI.",
        )
        vision_model: str = Field(
            default="qwen2.5vl:latest",
            description="Local multimodal model used exclusively for OCR and layout extraction.",
        )
        max_image_side: int = Field(
            default=1600,
            description="Resize screenshots whose longest side exceeds this pixel limit (saves VRAM & latency).",
        )
        timeout_seconds: int = Field(
            default=90,
            description="HTTP timeout for the local vision extraction call.",
        )
        extraction_prompt: str = Field(
            default=(
                "Extract all visible facts from this image accurately without guessing. "
                "Preserve exact text, numbers, table rows (in Markdown), code snippets, "
                "error messages, and key UI labels. Be concise and factual."
            ),
            description="System/user prompt sent to the vision model.",
        )
        keep_raw_images: bool = Field(
            default=False,
            description="Keep False for text-only reasoning models like qwen2.5:32b.",
        )

    def __init__(self) -> None:
        self.valves = self.Valves()

    def _run_vision_ocr(self, b64_image: str) -> str:
        endpoint = f"{self.valves.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.valves.vision_model,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {
                    "role": "user",
                    "content": self.valves.extraction_prompt,
                    "images": [b64_image],
                }
            ],
        }
        resp = requests.post(endpoint, json=payload, timeout=self.valves.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        return str((data.get("message") or {}).get("content") or "").strip()

    def inlet(self, body: dict[str, Any], __user__: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Intercept incoming messages with images before they reach the text-only reasoning model."""
        messages = body.get("messages")
        if not isinstance(messages, list):
            return body

        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue

            images, user_text = extract_images_from_message(msg)
            if not images:
                continue

            extracted_blocks: list[str] = []
            for idx, data_url in enumerate(images, start=1):
                try:
                    b64_clean = downscale_image_data_url(data_url, max_side=self.valves.max_image_side)
                    vision_text = self._run_vision_ocr(b64_clean)
                    if vision_text:
                        extracted_blocks.append(f"[Image {idx} OCR / Structure]\n{vision_text}")
                except Exception as exc:
                    logger.warning("Vision Bridge failed on image %d: %s", idx, exc)
                    extracted_blocks.append(f"[Image {idx} extraction error: {exc}]")

            if not extracted_blocks:
                continue

            context_block = "\n\n".join(extracted_blocks)
            merged_text = (
                f"{user_text}\n\n<vision_ocr>\n{context_block}\n</vision_ocr>"
                if user_text
                else f"<vision_ocr>\n{context_block}\n</vision_ocr>"
            )

            if not self.valves.keep_raw_images:
                # Replace multimodal list with plain string so text-only 32B models accept it cleanly
                msg["content"] = merged_text
            else:
                new_content = []
                for part in msg.get("content", []):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        new_content.append(part)
                new_content.append({"type": "text", "text": merged_text})
                msg["content"] = new_content

        return body
