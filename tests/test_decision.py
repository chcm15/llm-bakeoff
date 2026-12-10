from bakeoff.config import DecisionRule
from bakeoff.decision import Candidate, decide
from bakeoff.stats import PairedDifference


def candidate(name, quality, cost, low, high, links=0, failures=0.0):
    diff = PairedDifference(mean=(low + high) / 2, low=low, high=high, n=36)
    return Candidate(name, quality, cost, failures, links, diff)


BEST = candidate("forte", 0.95, 0.010, 0.0, 0.0)


def test_cheapest_not_significantly_worse_model_wins():
    models = [BEST, candidate("medio", 0.93, 0.002, -0.05, 0.01)]
    decision = decide(models, DecisionRule())
    assert decision.best_quality == "forte"
    assert decision.chosen == "medio"


def test_significantly_worse_model_is_excluded():
    models = [BEST, candidate("fraco", 0.80, 0.001, -0.20, -0.08)]
    decision = decide(models, DecisionRule())
    assert decision.chosen == "forte"
    verdict = {v.name: v for v in decision.verdicts}["fraco"]
    assert not verdict.eligible
    assert "significativamente abaixo do melhor" in verdict.reasons[0]


def test_invented_link_excludes_even_a_cheap_good_model():
    models = [BEST, candidate("barato", 0.94, 0.001, -0.03, 0.02, links=1)]
    decision = decide(models, DecisionRule(max_invented_links=0))
    assert decision.chosen == "forte"


def test_failure_rate_gate():
    models = [BEST, candidate("instavel", 0.94, 0.001, -0.03, 0.02, failures=0.08)]
    assert decide(models, DecisionRule(max_failure_rate=0.05)).chosen == "forte"


def test_non_inferiority_is_stricter_than_not_worse():
    models = [BEST, candidate("medio", 0.93, 0.002, -0.06, 0.01)]
    assert decide(models, DecisionRule(test="not_worse")).chosen == "medio"
    strict = DecisionRule(test="non_inferior", quality_margin=0.05)
    strict_decision = decide(models, strict)
    assert strict_decision.chosen == "forte"
    assert "margem" in {v.name: v for v in strict_decision.verdicts}["medio"].reasons[0]
    relaxed = DecisionRule(test="non_inferior", quality_margin=0.10)
    assert decide(models, relaxed).chosen == "medio"


def test_no_eligible_model_returns_none():
    best_with_links = candidate("forte", 0.95, 0.010, 0.0, 0.0, links=2)
    decision = decide([best_with_links], DecisionRule())
    assert decision.chosen is None


def test_rule_text_explains_the_rule():
    text = decide([BEST], DecisionRule()).rule_text
    assert "mais barato" in text and "link inventado" in text
