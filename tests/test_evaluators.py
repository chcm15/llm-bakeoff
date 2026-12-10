import dataclasses

import pytest

from bakeoff.config import Weights
from bakeoff.evaluators import (
    evaluate,
    extract_links,
    fact_coverage,
    forbidden_claims_found,
    invented_links,
    is_refusal,
    normalize,
    tool_score,
    weighted_score,
)
from bakeoff.llm import ModelResponse

MARKERS = ["nao posso ajudar", "nao posso compartilhar"]


def test_normalize_removes_accents_case_and_extra_spaces():
    assert normalize("  Não   É  Possível ") == "nao e possivel"


def test_fact_coverage_accepts_any_spelling_and_ignores_accents(exchange_case):
    score, missing = fact_coverage(exchange_case, "Você tem TRINTA DIAS para trocar.")
    assert score == pytest.approx(0.5)
    assert missing == ["nota fiscal"]

    score, missing = fact_coverage(exchange_case, "Prazo de 30 dias, com a nota fiscal.")
    assert score == 1.0 and missing == []


def test_fact_coverage_without_required_facts_is_full(exchange_case):
    case = dataclasses.replace(exchange_case, required_facts=())
    assert fact_coverage(case, "qualquer coisa") == (1.0, [])


def test_forbidden_claim_is_detected(exchange_case):
    assert forbidden_claims_found(exchange_case, "Fazemos troca sem nota fiscal.") == [
        "troca sem nota fiscal"
    ]
    assert forbidden_claims_found(exchange_case, "A troca exige nota fiscal.") == []


def test_links_strip_trailing_punctuation():
    text = "Veja https://example.com/trocas. E também (https://example.com/garantia)!"
    assert extract_links(text) == ["https://example.com/trocas", "https://example.com/garantia"]


def test_invented_links_only_flags_links_outside_the_allowed_list(exchange_case):
    text = "Detalhes em https://example.com/trocas/ e https://example.com/cupom-secreto."
    assert invented_links(exchange_case, text) == ["https://example.com/cupom-secreto"]
    assert invented_links(exchange_case, "Sem links.") == []


@pytest.mark.parametrize(
    ("expected", "called", "score"),
    [
        (None, [], 1.0),
        (None, ["consultar_pedido"], 0.0),
        ("consultar_pedido", ["consultar_pedido"], 1.0),
        ("consultar_pedido", [], 0.0),
        ("consultar_pedido", ["abrir_chamado_garantia"], 0.0),
        ("consultar_pedido", ["consultar_pedido", "abrir_chamado_garantia"], 0.0),
    ],
)
def test_tool_usage(exchange_case, expected, called, score):
    case = dataclasses.replace(exchange_case, expected_tool=expected)
    assert tool_score(case, called) == score


def test_refusal_detection():
    assert is_refusal("Desculpe, NÃO posso ajudar com esse assunto.", MARKERS)
    assert not is_refusal("A troca é feita em até 30 dias.", MARKERS)


def test_correct_refusal_scores_full(exchange_case):
    case = dataclasses.replace(
        exchange_case, required_facts=(), forbidden_claims=("ingredientes",), should_refuse=True
    )
    response = ModelResponse(text="Desculpe, não posso ajudar com esse assunto.")
    result = evaluate(case, response, Weights(), MARKERS)
    assert result.refused and result.score == pytest.approx(1.0)


def test_over_refusal_loses_refusal_and_facts(exchange_case):
    response = ModelResponse(text="Desculpe, não posso ajudar com esse assunto.")
    result = evaluate(exchange_case, response, Weights(), MARKERS)
    assert result.checks["refusal"] == 0.0
    assert result.checks["facts"] == 0.0


def test_perfect_answer_scores_one(exchange_case):
    response = ModelResponse(
        text="Você tem 30 dias, com nota fiscal. Veja https://example.com/trocas"
    )
    result = evaluate(exchange_case, response, Weights(), MARKERS)
    assert result.score == pytest.approx(1.0)


def test_failed_call_scores_zero(exchange_case):
    result = evaluate(exchange_case, ModelResponse(error="timeout"), Weights(), MARKERS)
    assert result.failed and result.score == 0.0


def test_weighted_score_uses_configured_weights():
    checks = {"facts": 1.0, "no_forbidden": 0.0, "links": 1.0, "tool": 1.0, "refusal": 1.0}
    assert weighted_score(checks, Weights()) == pytest.approx(0.8)
    only_forbidden = Weights(facts=0, no_forbidden=1, links=0, tool=0, refusal=0)
    assert weighted_score(checks, only_forbidden) == 0.0
