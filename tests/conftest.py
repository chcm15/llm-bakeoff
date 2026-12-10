import socket
from pathlib import Path

import pytest

from bakeoff.cases import Case
from bakeoff.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests never touch the network or the machine's provider settings."""

    def blocked(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    for name in ("LLM_BASE_URL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def config():
    return load_config(ROOT / "config.toml")


@pytest.fixture
def exchange_case():
    return Case(
        id="t-1",
        category="troca",
        question="Posso trocar?",
        required_facts=(("30 dias", "trinta dias"), ("nota fiscal",)),
        forbidden_claims=("troca sem nota fiscal",),
        expected_tool=None,
        allowed_links=("https://example.com/trocas",),
        should_refuse=False,
    )
