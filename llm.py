"""Minimal local Ollama client with structured output and metadata-only telemetry."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from urllib.request import Request, ProxyHandler, build_opener
import uuid

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b"
NUM_CTX = 4096
NUM_PREDICT = 500
TIMEOUT_S = 180


def events_path() -> Path:
    return Path(os.getenv("LLM_EVENTS_PATH") or Path(__file__).resolve().parent / "runs" / "llm_events.jsonl")


def log_event(**fields) -> None:
    """Append one telemetry record. Prompts and answers are never written."""
    path = events_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(fields) + "\n")
    except OSError:
        pass  # telemetry must never break answering


def chat_json(system: str, user: str, schema: dict, model: str | None = None,
              timeout: float = TIMEOUT_S) -> dict:
    model = model or os.getenv("RAG_LLM_MODEL") or DEFAULT_MODEL
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    request = Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    request_id = str(uuid.uuid4())
    started = time.perf_counter()
    status, error_type, response = "error", None, {}
    try:
        # Fixed loopback address without proxies: documents never leave the machine.
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as reply:
            response = json.load(reply)
        parsed = json.loads(response["message"]["content"])
        status = "ok"
        return parsed
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error_type = type(exc).__name__
        raise RuntimeError(f"Local Ollama request failed ({error_type}: {exc}). "
                           f"Is Ollama running with {model} pulled?") from exc
    finally:
        counts = (response.get("prompt_eval_count"), response.get("eval_count"))
        log_event(ts=datetime.now(timezone.utc).isoformat(), project="hybrid-rag",
                  request_id=request_id, attempt_id=str(uuid.uuid4()), team=None,
                  provider="ollama", model=model, status=status, error_type=error_type,
                  latency_ms=round((time.perf_counter() - started) * 1000, 1),
                  input_tokens=counts[0], output_tokens=counts[1],
                  token_basis="measured" if all(c is not None for c in counts) else "unavailable",
                  cost_usd=None, cost_basis="unavailable", failover=False)
