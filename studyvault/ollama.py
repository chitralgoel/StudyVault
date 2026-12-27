"""Small, explicit adapter for the loopback Ollama generation API."""
from dataclasses import dataclass
import time

import httpx

from .config import MODELS, Model, Settings


class OllamaError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Generation:
    model: str
    answer: str
    context_length: int
    wall_seconds: float
    prompt_tokens: int | None
    generated_tokens: int | None
    generation_tokens_per_second: float | None
    stop_reason: str | None


class LocalOllama:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    def generate(self, prompt: str, model: Model | None = None, *,
                 response_format: dict | None = None, output_tokens: int | None = None) -> Generation:
        model = model or self.settings.model
        if model not in MODELS:
            raise OllamaError(400, "Only approved local models are supported.")
        max_tokens = self.settings.num_predict if output_tokens is None else output_tokens
        if not 1 <= max_tokens < self.settings.num_ctx:
            raise OllamaError(400, "Invalid generation token budget.")
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": self.settings.num_ctx,
                "num_predict": max_tokens,
                "temperature": 0,
            },
        }
        if response_format is not None:
            body["format"] = response_format
        started = time.perf_counter()
        try:
            # Fixed loopback endpoint, no proxy, redirects, credentials, or cloud fallback.
            with httpx.Client(
                base_url="http://127.0.0.1:11434",
                timeout=self.settings.timeout_seconds,
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = client.post("/api/generate", json=body)
                if response.status_code == 404:
                    raise OllamaError(503, f"Model unavailable. Run: ollama pull {model}")
                response.raise_for_status()
                result = response.json()
        except httpx.TimeoutException as exc:
            raise OllamaError(504, "Ollama timed out; check model and GPU memory.") from exc
        except httpx.ConnectError as exc:
            raise OllamaError(503, "Cannot reach local Ollama. Start Ollama and retry.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(502, "Ollama returned an unexpected response.") from exc

        if not isinstance(result, dict) or result.get("done") is not True or not isinstance(result.get("response"), str):
            raise OllamaError(502, "Ollama returned an incomplete generation.")
        answer = result["response"].strip()
        if not answer:
            raise OllamaError(502, "Ollama returned an empty answer.")
        elapsed = time.perf_counter() - started
        def count(key: str) -> int | None:
            value = result.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        generated = count("eval_count")
        duration = count("eval_duration")
        rate = generated * 1e9 / duration if generated is not None and duration else None
        return Generation(
            model=model,
            answer=answer,
            context_length=self.settings.num_ctx,
            wall_seconds=round(elapsed, 3),
            prompt_tokens=count("prompt_eval_count"),
            generated_tokens=generated,
            generation_tokens_per_second=round(rate, 2) if rate is not None else None,
            stop_reason=result.get("done_reason") if isinstance(result.get("done_reason"), str) else None,
        )
