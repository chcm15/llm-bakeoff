import json
from dataclasses import replace

import pytest

from bakeoff.cases import load_cases
from bakeoff.config import ConfigError, ModelSpec
from bakeoff.fake import FakeModel, FakeProfile
from bakeoff.llm import CompletionRequest, build_model

from .conftest import ROOT


def request_for(case, seed=1):
    return CompletionRequest("prompt de sistema", case, 0.0, 400, seed)


def test_dataset_shape():
    cases = load_cases(ROOT / "data" / "cases.jsonl")
    categories = {case.category for case in cases}
    assert len(cases) == 36
    assert len(categories) == 6
    for case in cases:
        assert all(link.startswith("https://example.com/") for link in case.allowed_links)
        assert case.should_refuse == (case.category in {"fora_de_escopo", "dado_de_terceiro"})
        if case.expected_tool:
            assert case.tool_result


def test_fake_model_is_deterministic_for_a_seed(exchange_case):
    model = FakeModel("modelo-x", FakeProfile())
    first = model.complete(request_for(exchange_case, seed=10))
    again = model.complete(request_for(exchange_case, seed=10))
    other = model.complete(request_for(exchange_case, seed=11))
    assert first == again
    assert (first.text, first.latency_ms) != (other.text, other.latency_ms)


def test_same_seed_gives_independent_noise_per_model(exchange_case):
    a = FakeModel("modelo-a", FakeProfile()).complete(request_for(exchange_case, seed=10))
    b = FakeModel("modelo-b", FakeProfile()).complete(request_for(exchange_case, seed=10))
    assert a != b


def test_perfect_profile_answers_with_every_fact(exchange_case):
    profile = FakeProfile(
        fact_recall=1, forbidden_claim_rate=0, invented_link_rate=0, failure_rate=0,
        over_refusal_rate=0,
    )
    response = FakeModel("ideal", profile).complete(request_for(exchange_case))
    assert "30 dias" in response.text and "nota fiscal" in response.text
    assert response.input_tokens > 0 and response.output_tokens > 0


def test_unknown_fake_parameter_is_rejected():
    with pytest.raises(ConfigError):
        FakeProfile.from_params({"qualidade": 1})


def test_real_provider_requires_environment_variables():
    spec = ModelSpec("real-1", "openai_compatible", {"remote_name": "x"})
    with pytest.raises(ConfigError):
        build_model(spec)


def test_openai_compatible_client_with_a_mock_transport(exchange_case):
    httpx = pytest.importorskip("httpx")
    from bakeoff.openai_compat import OpenAICompatibleModel

    case = replace(exchange_case, expected_tool="consultar_pedido", tool_result="Entregue há 12 dias.")
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "consultar_pedido", "arguments": "{}"},
                }],
            }
        else:
            message = {"role": "assistant", "content": "Você tem 30 dias com a nota fiscal."}
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    model = OpenAICompatibleModel(
        "real-1", "nome-remoto", "https://example.com/v1", "chave-de-teste",
        transport=httpx.MockTransport(handler),
    )
    response = model.complete(request_for(case, seed=9))
    assert response.error is None
    assert response.tools_called == ["consultar_pedido"]
    assert response.text.startswith("Você tem 30 dias")
    assert (response.input_tokens, response.output_tokens) == (200, 20)
    assert calls[0]["seed"] == 9 and calls[0]["temperature"] == 0.0
    assert calls[1]["messages"][-1] == {
        "role": "tool", "tool_call_id": "c1", "content": "Entregue há 12 dias."
    }


def test_openai_compatible_client_reports_http_errors(exchange_case):
    httpx = pytest.importorskip("httpx")
    from bakeoff.openai_compat import OpenAICompatibleModel

    model = OpenAICompatibleModel(
        "real-1", "nome-remoto", "https://example.com/v1", "chave-de-teste",
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    response = model.complete(request_for(exchange_case))
    assert response.failed and "HTTPStatusError" in response.error
