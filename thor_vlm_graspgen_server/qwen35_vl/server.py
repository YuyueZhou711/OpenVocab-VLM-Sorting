"""Qwen3.5-9B Multimodal VLM FastAPI service for Jetson Thor.

Loads raw ``Qwen/Qwen3.5-9B`` BF16 weights via HuggingFace ``transformers``
and exposes:
  - ``GET  /health``
  - ``GET  /v1/models``
  - ``POST /v1/chat/completions``  (OpenAI-compatible multimodal chat API)
  - ``POST /classify``             (robotics object recognition helper)
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import json
import os
import re
import threading
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field
import torch
from transformers import AutoProcessor
import uvicorn

try:
    from transformers import Qwen3_5ForConditionalGeneration as _ModelCls
except ImportError:
    from transformers import AutoModelForImageTextToText as _ModelCls


MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/models/Qwen3.5-9B")
MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3.5-9B")
DEFAULT_ENABLE_THINKING = os.environ.get("QWEN_DEFAULT_ENABLE_THINKING", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MAX_IMAGE_PIXELS = int(os.environ.get("QWEN_MAX_IMAGE_PIXELS", "1048576"))
MIN_IMAGE_PIXELS = int(os.environ.get("QWEN_MIN_IMAGE_PIXELS", "3136"))


def _decode_image_from_url_or_b64(src: str) -> Image.Image:
    s = src.strip()
    if s.startswith("data:"):
        _, b64_part = s.split(",", 1)
        raw = base64.b64decode(b64_part)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if s.startswith("http://") or s.startswith("https://"):
        import urllib.request

        with urllib.request.urlopen(s, timeout=10) as resp:
            raw = resp.read()
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if os.path.exists(s):
        return Image.open(s).convert("RGB")
    raw = base64.b64decode(s)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _resize_if_needed(img: Image.Image, max_pixels: int = MAX_IMAGE_PIXELS) -> Image.Image:
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = (max_pixels / float(w * h)) ** 0.5
    new_w = max(28, int(round(w * scale / 14.0) * 14))
    new_h = max(28, int(round(h * scale / 14.0) * 14))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def _strip_think_tags(text: str) -> tuple[str, str]:
    """Split optional <think>...</think> reasoning block from final answer."""
    m = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if not m:
        return text.strip(), ""
    reasoning = m.group(1).strip()
    answer = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return answer, reasoning


class Qwen35Engine:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.processor: Any = None
        self.model: Any = None
        self.load_time_s: float = 0.0
        self.loaded_at: float = 0.0
        self._lock = threading.Lock()

    def load(self) -> None:
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            min_pixels=MIN_IMAGE_PIXELS,
            max_pixels=MAX_IMAGE_PIXELS,
            trust_remote_code=True,
        )
        self.model = _ModelCls.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).eval()
        self.load_time_s = time.perf_counter() - t0
        self.loaded_at = time.time()
        print(
            f"[qwen35-vl] Loaded {self.model_path} ({_ModelCls.__name__}) "
            f"in {self.load_time_s:.2f}s on {self.model.device}",
            flush=True,
        )

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        enable_thinking: bool = DEFAULT_ENABLE_THINKING,
    ) -> dict[str, Any]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded")

        t0 = time.perf_counter()
        # Normalize OpenAI-style messages into HF chat_template format with PIL Images.
        hf_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, str):
                hf_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
                continue
            parts: list[dict[str, Any]] = []
            for item in content:
                itype = item.get("type", "text")
                if itype == "text":
                    parts.append({"type": "text", "text": str(item.get("text", ""))})
                elif itype == "image_url":
                    url_obj = item.get("image_url", {})
                    url_str = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
                    img = _resize_if_needed(_decode_image_from_url_or_b64(url_str))
                    parts.append({"type": "image", "image": img})
                elif itype == "image":
                    raw_img = item.get("image") or item.get("url") or ""
                    img = raw_img if isinstance(raw_img, Image.Image) else _decode_image_from_url_or_b64(str(raw_img))
                    parts.append({"type": "image", "image": _resize_if_needed(img)})
            hf_messages.append({"role": role, "content": parts})

        template_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        # Qwen3/3.5 chat template supports enable_thinking=False for low-latency direct answers.
        try:
            inputs = self.processor.apply_chat_template(
                hf_messages,
                enable_thinking=enable_thinking,
                **template_kwargs,
            )
        except TypeError:
            inputs = self.processor.apply_chat_template(hf_messages, **template_kwargs)

        t_prep = time.perf_counter()
        with self._lock:
            inputs = {
                k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(temperature > 1e-5),
            }
            if temperature > 1e-5:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, **gen_kwargs)

            trimmed = out_ids[:, prompt_tokens:]
            completion_tokens = int(trimmed.shape[-1])
            raw_text = self.processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

        t_end = time.perf_counter()
        answer, reasoning = _strip_think_tags(raw_text)
        return {
            "content": answer,
            "reasoning_content": reasoning,
            "raw_text": raw_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prep_ms": round((t_prep - t0) * 1000.0, 2),
            "gen_ms": round((t_end - t_prep) * 1000.0, 2),
            "total_ms": round((t_end - t0) * 1000.0, 2),
        }


engine = Qwen35Engine(MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    yield


app = FastAPI(title="Thor Qwen3.5-9B VLM Service", lifespan=lifespan)


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[dict[str, Any]]
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    enable_thinking: bool = DEFAULT_ENABLE_THINKING


class ClassifyRequest(BaseModel):
    crop_b64: str
    scene_b64: str | None = None
    candidate_categories: list[str] = Field(
        default_factory=lambda: ["pen", "bottle", "cup", "container", "box", "other"]
    )
    instruction: str | None = None
    max_tokens: int = Field(default=160, ge=16, le=1024)
    enable_thinking: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    mem_alloc_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    mem_res_mb = (
        round(torch.cuda.memory_reserved() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "status": "ok" if engine.model is not None else "loading",
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "model_class": _ModelCls.__name__,
        "dtype": "bfloat16",
        "device": str(engine.model.device) if engine.model is not None else "none",
        "load_time_s": round(engine.load_time_s, 2),
        "cuda_allocated_mb": mem_alloc_mb,
        "cuda_reserved_mb": mem_res_mb,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(engine.loaded_at or time.time()),
                "owned_by": "thor-local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
    try:
        res = engine.generate(
            req.messages,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            enable_thinking=req.enable_thinking,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    msg_obj: dict[str, Any] = {"role": "assistant", "content": res["content"]}
    if res["reasoning_content"]:
        msg_obj["reasoning_content"] = res["reasoning_content"]

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model or MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": msg_obj,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
        },
        "timing": {
            "prep_ms": res["prep_ms"],
            "gen_ms": res["gen_ms"],
            "total_ms": res["total_ms"],
        },
    }


@app.post("/classify")
def classify_object(req: ClassifyRequest) -> dict[str, Any]:
    cats = ", ".join(req.candidate_categories)
    prompt = req.instruction or (
        "You are a robotic sorting perception module. "
        "Identify the main foreground object shown in the cropped image"
        + (" (the second image provides full tabletop context)." if req.scene_b64 else ".")
        + f" Choose the best category from [{cats}]. "
        'Reply ONLY with valid JSON: {"object_name": "...", "category": "...", '
        '"material_or_shape": "...", "grasp_hint": "...", "confidence": 0.0-1.0}.'
    )
    content: list[dict[str, Any]] = [
        {"type": "image", "image": req.crop_b64},
    ]
    if req.scene_b64:
        content.append({"type": "image", "image": req.scene_b64})
    content.append({"type": "text", "text": prompt})

    try:
        res = engine.generate(
            [{"role": "user", "content": content}],
            max_new_tokens=req.max_tokens,
            temperature=0.0,
            enable_thinking=req.enable_thinking,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Classify error: {exc}") from exc

    parsed: dict[str, Any] | None = None
    text = res["content"]
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            parsed = None

    return {
        "parsed": parsed,
        "content": text,
        "timing": {
            "prep_ms": res["prep_ms"],
            "gen_ms": res["gen_ms"],
            "total_ms": res["total_ms"],
        },
    }


if __name__ == "__main__":
    host = os.environ.get("QWEN_HOST", "0.0.0.0")
    port = int(os.environ.get("QWEN_PORT", "8767"))
    uvicorn.run(app, host=host, port=port, log_level="info")
