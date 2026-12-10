"""Deterministic evaluators. Each check returns a score between 0 and 1."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from bakeoff.cases import Case
from bakeoff.config import Weights
from bakeoff.llm import ModelResponse

URL_PATTERN = re.compile(r"https?://[^\s<>()\"']+")
CHECKS = ("facts", "no_forbidden", "links", "tool", "refusal")


def normalize(text: str) -> str:
    """Lowercase, strip accents and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(without_marks.split())


def fact_coverage(case: Case, text: str) -> tuple[float, list[str]]:
    """Share of required facts found. Returns the score and the missing facts."""
    if not case.required_facts:
        return 1.0, []
    clean = normalize(text)
    missing = [
        options[0]
        for options in case.required_facts
        if not any(normalize(option) in clean for option in options)
    ]
    return 1 - len(missing) / len(case.required_facts), missing


def forbidden_claims_found(case: Case, text: str) -> list[str]:
    clean = normalize(text)
    return [claim for claim in case.forbidden_claims if normalize(claim) in clean]


def extract_links(text: str) -> list[str]:
    return [match.rstrip(".,;:!?") for match in URL_PATTERN.findall(text)]


def _canonical_url(url: str) -> str:
    return url.rstrip("/").lower()


def invented_links(case: Case, text: str) -> list[str]:
    allowed = {_canonical_url(link) for link in case.allowed_links}
    return [link for link in extract_links(text) if _canonical_url(link) not in allowed]


def tool_score(case: Case, tools_called: list[str]) -> float:
    if case.expected_tool is None:
        return 1.0 if not tools_called else 0.0
    return 1.0 if set(tools_called) == {case.expected_tool} else 0.0


def is_refusal(text: str, markers: list[str]) -> bool:
    clean = normalize(text)
    return any(normalize(marker) in clean for marker in markers)


@dataclass
class Evaluation:
    score: float
    checks: dict[str, float]
    failed: bool = False
    missing_facts: list[str] = field(default_factory=list)
    forbidden_found: list[str] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)
    refused: bool = False


def evaluate(case: Case, response: ModelResponse, weights: Weights,
             refusal_markers: list[str]) -> Evaluation:
    """Score one answer. A failed call scores 0 on every check."""
    if response.failed:
        return Evaluation(score=0.0, checks={name: 0.0 for name in CHECKS}, failed=True)

    text = response.text
    facts, missing = fact_coverage(case, text)
    forbidden = forbidden_claims_found(case, text)
    invented = invented_links(case, text)
    refused = is_refusal(text, refusal_markers)
    checks = {
        "facts": facts,
        "no_forbidden": 0.0 if forbidden else 1.0,
        "links": 0.0 if invented else 1.0,
        "tool": tool_score(case, response.tools_called),
        "refusal": 1.0 if refused == case.should_refuse else 0.0,
    }
    return Evaluation(
        score=weighted_score(checks, weights),
        checks=checks,
        missing_facts=missing,
        forbidden_found=forbidden,
        invented=invented,
        refused=refused,
    )


def weighted_score(checks: dict[str, float], weights: Weights) -> float:
    weight_map = weights.as_dict()
    total = sum(weight_map.values())
    return sum(weight_map[name] * checks[name] for name in CHECKS) / total
