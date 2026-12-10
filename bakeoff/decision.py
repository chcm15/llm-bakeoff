"""Explicit decision rule: the cheapest model that passes every gate."""

from __future__ import annotations

from dataclasses import dataclass, field

from bakeoff.config import DecisionRule
from bakeoff.stats import PairedDifference


@dataclass(frozen=True)
class Candidate:
    name: str
    quality: float
    cost_per_case: float
    failure_rate: float
    invented_links: int
    diff_to_best: PairedDifference


@dataclass
class Verdict:
    name: str
    eligible: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class Decision:
    chosen: str | None
    best_quality: str
    verdicts: list[Verdict]
    rule_text: str


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def describe_rule(rule: DecisionRule) -> str:
    bound = "superior" if rule.test == "not_worse" else "inferior"
    meaning = (
        "a perda de qualidade não é significativa"
        if rule.test == "not_worse"
        else "a perda de qualidade é comprovadamente menor que a margem"
    )
    links = (
        "nenhuma resposta com link inventado"
        if rule.max_invented_links == 0
        else f"no máximo {rule.max_invented_links} resposta(s) com link inventado"
    )
    return (
        f"escolher o modelo mais barato por caso entre os que cumprem todas as condições: "
        f"(1) o limite {bound} do IC da diferença de qualidade para o melhor modelo é "
        f">= {fmt(0.0 - rule.quality_margin)} ({meaning}); "
        f"(2) {links}; "
        f"(3) taxa de falhas <= {fmt(rule.max_failure_rate * 100, 1)}%."
    )


def decide(candidates: list[Candidate], rule: DecisionRule) -> Decision:
    best = max(candidates, key=lambda c: (c.quality, -c.cost_per_case))
    verdicts = []
    for candidate in candidates:
        reasons = []
        diff = candidate.diff_to_best
        bound = diff.high if rule.test == "not_worse" else diff.low
        if candidate.name != best.name and bound < -rule.quality_margin:
            interval = f"IC [{fmt(diff.low)}; {fmt(diff.high)}]"
            if rule.test == "not_worse":
                reasons.append(f"qualidade significativamente abaixo do melhor ({interval})")
            else:
                reasons.append(
                    f"perda de qualidade pode passar da margem de {fmt(rule.quality_margin)} ({interval})"
                )
        if candidate.invented_links > rule.max_invented_links:
            reasons.append(f"{candidate.invented_links} resposta(s) com link inventado")
        if candidate.failure_rate > rule.max_failure_rate:
            reasons.append(f"taxa de falhas de {fmt(candidate.failure_rate * 100, 1)}%")
        verdicts.append(Verdict(candidate.name, eligible=not reasons, reasons=reasons))

    eligible = [c for c, v in zip(candidates, verdicts) if v.eligible]
    chosen = min(eligible, key=lambda c: (c.cost_per_case, -c.quality, c.name)) if eligible else None
    return Decision(
        chosen=chosen.name if chosen else None,
        best_quality=best.name,
        verdicts=verdicts,
        rule_text=describe_rule(rule),
    )
