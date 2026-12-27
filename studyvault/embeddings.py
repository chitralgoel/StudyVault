"""Local Nomic embedding adapter; explicit prefixes, no input truncation."""
from dataclasses import dataclass
import httpx
import numpy as np
from .config import Settings
from .ollama import OllamaError

PREFIX_VERSION = "nomic-search-v1"
BATCH_SIZE = 16


@dataclass(frozen=True)
class EmbeddingIdentity:
    model: str
    digest: str
    prefix_version: str = PREFIX_VERSION


class LocalEmbeddings:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            with httpx.Client(base_url="http://127.0.0.1:11434", timeout=self.settings.timeout_seconds,
                    trust_env=False, follow_redirects=False, transport=self.transport) as client:
                response = client.request(method, path, json=body)
                if response.status_code == 404:
                    raise OllamaError(503, f"Embedding model unavailable. Run: ollama pull {self.settings.embedding_model}")
                if response.status_code == 400:
                    raise OllamaError(422, "Ollama rejected the embedding input. Check the model and input length; truncation is disabled.")
                response.raise_for_status()
                obj = response.json()
                if not isinstance(obj, dict):
                    raise ValueError("Expected JSON object")
                return obj
        except httpx.TimeoutException as exc:
            raise OllamaError(504, "Ollama embedding request timed out.") from exc
        except httpx.ConnectError as exc:
            raise OllamaError(503, "Cannot reach local Ollama. Start Ollama and retry.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(502, "Ollama returned an unexpected embedding response.") from exc

    def identity(self) -> EmbeddingIdentity:
        result = self._request("GET", "/api/tags")
        models = result.get("models")
        if not isinstance(models, list):
            raise OllamaError(502, "Ollama did not return an installed model list.")
        name = self.settings.embedding_model
        for item in models:
            if isinstance(item, dict) and name in (item.get("name"), item.get("model")):
                digest = item.get("digest")
                if isinstance(digest, str) and digest.strip():
                    return EmbeddingIdentity(name, digest)
                raise OllamaError(502, "Installed embedding model has no digest.")
        raise OllamaError(503, f"Embedding model unavailable. Run: ollama pull {name}")

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        if not texts or len(texts) > BATCH_SIZE or any(not t.strip() for t in texts):
            raise ValueError("Embedding batch must contain 1–16 nonempty strings.")
        prefix = "search_query: " if query else "search_document: "
        result = self._request("POST", "/api/embed", {"model": self.settings.embedding_model,
            "input": [prefix + text for text in texts], "truncate": False,
            "options": {"num_ctx": 2048}})
        try:
            values = result["embeddings"]
            if (not isinstance(values, list) or len(values) != len(texts) or
                    not all(isinstance(v, list) and v and len(v) <= 8192 and
                            all(type(x) in (int, float) for x in v) for v in values)):
                raise ValueError("Invalid embedding rows")
            with np.errstate(over="ignore", invalid="ignore"):
                array = np.asarray(values, dtype=np.float32)
                norms = np.linalg.norm(array.astype(np.float64), axis=1)
            if array.ndim != 2 or not np.isfinite(array).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
                raise ValueError("Invalid embedding values")
            return (array / norms[:, None]).astype(np.float32)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise OllamaError(502, "Ollama returned malformed, zero-length or nonfinite vectors.") from exc
