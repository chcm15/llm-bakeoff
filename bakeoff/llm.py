"""Shared request/response types, tool definitions and the model factory."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from bakeoff.cases import Case
from bakeoff.config import ConfigError, ModelSpec

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "consultar_pedido",
            "description": "Consulta a situação dos pedidos do cliente desta conversa.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abrir_chamado_garantia",
            "description": "Abre um chamado de garantia para um produto do cliente desta conversa.",
            "parameters": {
                "type": "object",
                "properties": {"descricao": {"type": "string"}},
                "required": ["descricao"],
            },
        },
    },
]
TOOL_NAMES = [spec["function"]["name"] for spec in TOOL_SPECS]


@dataclass(frozen=True)
class CompletionRequest:
    system_prompt: str
    case: Case
    temperature: float
    max_output_tokens: int
    seed: int


@dataclass
class ModelResponse:
    text: str = ""
    tools_called: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None


class ChatModel(Protocol):
    name: str

    def complete(self, request: CompletionRequest) -> ModelResponse: ...


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token)."""
    return math.ceil(len(text) / 4) if text else 0


def build_model(spec: ModelSpec) -> ChatModel:
    if spec.provider == "fake":
        from bakeoff.fake import FakeModel, FakeProfile

        return FakeModel(spec.name, FakeProfile.from_params(spec.params))
    if spec.provider == "openai_compatible":
        from bakeoff.openai_compat import OpenAICompatibleModel

        base_url, api_key = provider_credentials()
        return OpenAICompatibleModel(
            name=spec.name,
            remote_name=spec.params.get("remote_name", spec.name),
            base_url=base_url,
            api_key=api_key,
            timeout_s=float(spec.params.get("timeout_s", 60)),
        )
    raise ConfigError(f"unknown provider: {spec.provider}")


def provider_credentials() -> tuple[str, str]:
    """Read LLM_BASE_URL and LLM_API_KEY. Only called for real provider models."""
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise ConfigError("a real provider needs LLM_BASE_URL and LLM_API_KEY")
    return base_url, api_key


def load_env_file(path: Path, keys: tuple[str, ...] = ("LLM_BASE_URL", "LLM_API_KEY")) -> None:
    """Load only the given keys from a local .env file, without overriding the environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.strip() in keys and value.strip():
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))
