import pytest

from bakeoff.config import Price
from bakeoff.cost import call_cost, projected_cost


def test_call_cost_from_tokens_and_price():
    price = Price(input_per_million=2.0, output_per_million=8.0)
    # 1,000 input tokens: 0.002; 500 output tokens: 0.004.
    assert call_cost(1000, 500, price) == pytest.approx(0.006)


def test_zero_tokens_cost_nothing():
    assert call_cost(0, 0, Price(3.0, 15.0)) == 0.0


def test_projection_for_one_thousand_conversations():
    assert projected_cost(0.00062) == pytest.approx(0.62)
    assert projected_cost(0.002, conversations=500) == pytest.approx(1.0)


def test_report_costs_are_consistent_with_records(config):
    from dataclasses import replace

    from bakeoff.runner import run_bakeoff

    result = run_bakeoff(replace(config, repetitions=1, bootstrap_samples=200))
    for summary in result.summaries:
        ok = [r for r in result.records if r.model == summary.name and not r.response.failed]
        expected = sum(
            call_cost(r.response.input_tokens, r.response.output_tokens, config.pricing[r.model])
            for r in ok
        ) / len(ok)
        assert summary.cost_per_case == pytest.approx(expected)
        assert summary.cost_per_1000 == pytest.approx(expected * 1000)
