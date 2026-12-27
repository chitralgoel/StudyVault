"""Local runtime configuration; no secrets are read or stored in M1."""
from dataclasses import dataclass
import os
from typing import Literal

Model = Literal["qwen3:4b", "qwen3.5:4b"]
MODELS = ("qwen3:4b", "qwen3.5:4b")
EMBED_MODELS = ("nomic-embed-text:latest", "nomic-embed-text:v1.5", "nomic-embed-text:137m-v1.5-fp16")


@dataclass(frozen=True)
class Settings:
    model: Model = "qwen3.5:4b"
    num_ctx: int = 8192
    num_predict: int = 512
    timeout_seconds: float = 180.0
    embedding_model: str = "nomic-embed-text:latest"

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"Only these local models are allowed: {MODELS}")
        if self.embedding_model not in EMBED_MODELS:
            raise ValueError(f"Only approved Nomic embedding models are allowed: {EMBED_MODELS}")
        if not 4096 <= self.num_ctx <= 32768:
            raise ValueError("STUDYVAULT_NUM_CTX must be between 4096 and 32768")
        if not 1 <= self.num_predict < self.num_ctx:
            raise ValueError("num_predict must be positive and smaller than num_ctx")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model=os.environ.get("STUDYVAULT_MODEL", "qwen3.5:4b"),
            num_ctx=int(os.environ.get("STUDYVAULT_NUM_CTX", "8192")),
            embedding_model=os.environ.get("STUDYVAULT_EMBED_MODEL", "nomic-embed-text:latest"),
        )
