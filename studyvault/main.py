"""M1: minimal API for checking the local model connection."""
from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Model, Settings
from .ollama import LocalOllama, OllamaError


class ModelTestRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3000)]
    model: Model | None = None


def create_app(settings: Settings | None = None, provider: LocalOllama | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    provider = provider or LocalOllama(settings)
    app = FastAPI(title="StudyVault AI", version="0.1.0-m1")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.get("/health")
    def health():
        # App liveness only. The model smoke test verifies Ollama readiness.
        return {"status": "ok", "milestone": "M1", "default_model": settings.model,
                "context_length": settings.num_ctx, "mode": "local"}

    @app.post("/api/model-test")
    def model_test(request: ModelTestRequest):
        """Ungrounded smoke test only; document answers arrive in M4."""
        try:
            return asdict(provider.generate(request.prompt, request.model))
        except OllamaError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    return app


app = create_app()
