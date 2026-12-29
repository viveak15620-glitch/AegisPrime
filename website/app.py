"""AegisPrime Hugging Face Space backend (ZeroGPU, in-Space model).

The model runs INSIDE this Space on ZeroGPU free hardware via a
transformers pipeline -- no HF Inference Providers, no credits, no card,
no HF_TOKEN secret needed for chat.

Architecture (per Gradio "Server mode" + ZeroGPU docs):
- `import spaces` first, before torch/transformers touch CUDA.
- Model pipeline is instantiated at module scope on "cuda"; ZeroGPU
  handles the actual device mapping and packs the weights at startup.
- Inference lives in a separate `@spaces.GPU` function (never stacked
  with `@app.api`, which would bypass the GPU wrapper).
- `gradio.Server` serves the custom frontend at `/` plus plain FastAPI
  routes, and exposes chat through `@app.api(name="chat")` so the
  browser's @gradio/client forwards the HF iframe auth headers that
  ZeroGPU quota handling needs.
- `POST /api/chat` keeps the old OpenAI-style SSE contract
  (`data: {"choices":[{"delta":{"content": ...}}]}`) for compatibility;
  note plain-route calls may be treated as unauthenticated for quota,
  so the frontend prefers the Gradio client path.
- No login: anyone with the link can chat (subject to ZeroGPU quota).
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import spaces  # MUST be before torch / transformers
except Exception:  # local dev / mock tests without the spaces package
    class _SpacesFallback:
        @staticmethod
        def GPU(_fn=None, **_kwargs):
            def _wrap(fn):
                return fn
            return _wrap(_fn) if callable(_fn) else _wrap

    spaces = _SpacesFallback()  # type: ignore[assignment]

import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
# 3B bf16 ~= 6 GB weights: fits easily in a ZeroGPU slice, much better
# answers than 1.5B, still only a few seconds per short reply on the
# backing GPU. Set AEGISPRIME_MODEL=Qwen/Qwen2.5-1.5B-Instruct in Space
# variables for faster cold start / lower quota use if ever needed.
MODEL = os.environ.get("AEGISPRIME_MODEL", "Qwen/Qwen2.5-3B-Instruct")
MOCK = os.environ.get("AEGISPRIME_MOCK", "").strip() in ("1", "true", "yes")
# Hosted generation cap: the frontend asks up to 1100 tokens for
# "detail"; clamp so one reply stays inside a modest GPU reservation.
MAX_NEW_TOKENS_CAP = int(os.environ.get("AEGISPRIME_MAX_TOKENS", "768"))

_pipe = None
_model_error = ""


def _load_pipeline():
    """Load the model once at module scope (ZeroGPU packs it at startup)."""
    global _pipe, _model_error
    if MOCK:
        return None
    try:
        import torch
        from transformers import pipeline

        _pipe = pipeline(
            "text-generation",
            model=MODEL,
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_kwargs={"low_cpu_mem_usage": True},
        )
        tokenizer = _pipe.tokenizer
        if tokenizer is not None and tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    except Exception as exc:  # keep the site up; health/chat report it
        _model_error = f"{type(exc).__name__}: {exc}"[:300]
        _pipe = None
    return _pipe


_load_pipeline()


def _estimate_duration(messages_json: str, temperature: float, max_tokens: int) -> int:
    """ZeroGPU reservation (seconds) sized to the request.

    Quota is charged on the declared duration, not actual runtime, and
    anonymous visitors only get ~2 min/day, so keep this tight:
    short replies reserve 25s, detail replies up to 50s.
    """
    tokens = max(16, min(int(max_tokens or 260), MAX_NEW_TOKENS_CAP))
    if tokens <= 160:
        return 20
    if tokens <= 320:
        return 25
    if tokens <= 560:
        return 40
    return 50


def _clean_messages(messages: list[dict]) -> list[dict]:
    """Keep system + recent turns within a sane prompt budget."""
    cleaned = [
        {"role": m["role"], "content": str(m["content"]).strip()}
        for m in messages
        if m.get("role") in ("system", "user", "assistant") and str(m.get("content", "")).strip()
    ]
    if not cleaned:
        raise ValueError("No messages provided.")
    system = [m for m in cleaned if m["role"] == "system"][:1]
    rest = [m for m in cleaned if m["role"] != "system"]
    budget = 12_000  # characters of history, roughly 3k tokens
    kept: list[dict] = []
    used = 0
    for message in reversed(rest):
        used += len(message["content"])
        if kept and used > budget:
            break
        kept.append(message)
    kept.reverse()
    return system + kept


def _extract_text(result) -> str:
    """Normalise transformers pipeline chat output to plain text."""
    if isinstance(result, list) and result:
        result = result[0]
    if isinstance(result, dict):
        result = result.get("generated_text", "")
    if isinstance(result, list):  # chat format: list of message dicts
        for message in reversed(result):
            if isinstance(message, dict) and message.get("role") == "assistant":
                return str(message.get("content", "")).strip()
        return ""
    return str(result or "").strip()


@spaces.GPU(duration=_estimate_duration)
def _generate(messages_json: str, temperature: float, max_tokens: int) -> str:
    """Run the in-Space model on ZeroGPU. Args/return must be picklable."""
    messages = _clean_messages(json.loads(messages_json))
    tokens = max(16, min(int(max_tokens or 260), MAX_NEW_TOKENS_CAP))
    if MOCK:
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        return f"[mock ZeroGPU reply] You said: {last_user[:120]}"
    if _pipe is None:
        raise RuntimeError(f"Model failed to load: {_model_error or 'unknown error'}")
    kwargs: dict = {
        "max_new_tokens": tokens,
        "return_full_text": False,
        "repetition_penalty": 1.05,
    }
    if temperature and float(temperature) > 0:
        kwargs.update(
            do_sample=True,
            temperature=min(float(temperature), 1.5),
            top_p=0.9,
        )
    else:
        kwargs["do_sample"] = False
    text = _extract_text(_pipe(messages, **kwargs))
    if not text:
        raise RuntimeError("The model returned an empty answer. Please try again.")
    return text


def chat_api(messages_json: str, temperature: float = 0.4, max_tokens: int = 260) -> str:
    """Gradio API endpoint body; separate from the @spaces.GPU function."""
    try:
        return _generate(messages_json, float(temperature), int(max_tokens))
    except Exception as exc:
        message = str(exc)
        if "quota" in message.lower():
            raise RuntimeError(
                "ZeroGPU free quota for today is used up. Sign in to "
                "Hugging Face for more quota, or try again after it resets "
                "(24 hours after first use)."
            ) from exc
        raise RuntimeError(f"AegisPrime could not answer right now: {message[:240]}") from exc


# --- Server (custom frontend + Gradio queue/ZeroGPU) ----------------------
try:
    import gradio as gr
except Exception:  # local mock tests without gradio installed
    gr = None  # type: ignore[assignment]

if gr is not None and hasattr(gr, "Server"):
    app = gr.Server()
else:
    app = FastAPI(title="AegisPrime", docs_url=None, redoc_url=None, openapi_url=None)

demo = app  # HF Space runtime recognises `demo`


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=30_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=60)
    temperature: float = Field(default=0.4, ge=0, le=1.5)
    max_tokens: int = Field(default=260, ge=16, le=1_200)
    stream: bool = True


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html", media_type="text/html")


@app.get("/hacker.webp", include_in_schema=False)
async def hacker() -> FileResponse:
    return FileResponse(BASE_DIR / "hacker.webp", media_type="image/webp")


@app.get("/shield.webp", include_in_schema=False)
async def shield() -> FileResponse:
    return FileResponse(BASE_DIR / "shield.webp", media_type="image/webp")


@app.get("/api/health")
async def health() -> dict:
    ready = MOCK or _pipe is not None
    return {
        "ok": ready,
        "model": MODEL,
        "backend": "zerogpu-in-space",
        "auth_required": False,
        "token_configured": False,  # kept for old frontend compatibility
        "mock": MOCK,
        "error": _model_error or None,
    }


@app.post("/api/chat")
def chat(payload: ChatRequest):  # sync: FastAPI runs it in a threadpool
    """Old contract: OpenAI-style JSON or SSE delta chunks."""
    messages_json = json.dumps([m.model_dump() for m in payload.messages])
    try:
        text = chat_api(messages_json, payload.temperature, payload.max_tokens)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not payload.stream:
        return JSONResponse(
            {
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    def stream_response():
        # Generation already finished on ZeroGPU; emit in small chunks so
        # the existing frontend renders progressively.
        step = 24
        for start in range(0, len(text), step):
            chunk = {
                "model": MODEL,
                "choices": [
                    {"index": 0, "delta": {"content": text[start:start + step]}}
                ],
            }
            yield ("data: " + json.dumps(chunk) + "\n\n").encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        stream_response(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if gr is not None and hasattr(app, "api"):
    # Queued Gradio endpoint: the frontend calls this via @gradio/client,
    # which forwards HF iframe auth headers for ZeroGPU quota.
    app.api(name="chat", concurrency_limit=1)(chat_api)


if __name__ == "__main__":
    import inspect

    launch_kwargs: dict = {
        "server_name": "0.0.0.0",
        "server_port": int(os.environ.get("PORT", "7860")),
    }
    params = inspect.signature(app.launch).parameters
    if "ssr_mode" in params:
        launch_kwargs["ssr_mode"] = False
    app.launch(**launch_kwargs)
