"""Evaluation cases loaded from a JSONL file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    # Each required fact is a tuple of accepted spellings; any one counts.
    required_facts: tuple[tuple[str, ...], ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    expected_tool: str | None = None
    tool_result: str | None = None
    allowed_links: tuple[str, ...] = ()
    should_refuse: bool = False


def case_from_dict(data: dict) -> Case:
    facts = tuple(
        (fact,) if isinstance(fact, str) else tuple(fact) for fact in data.get("required_facts", [])
    )
    return Case(
        id=data["id"],
        category=data["category"],
        question=data["question"],
        required_facts=facts,
        forbidden_claims=tuple(data.get("forbidden_claims", [])),
        expected_tool=data.get("expected_tool"),
        tool_result=data.get("tool_result"),
        allowed_links=tuple(data.get("allowed_links", [])),
        should_refuse=bool(data.get("should_refuse", False)),
    )


def load_cases(path: str | Path) -> list[Case]:
    cases = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(case_from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: invalid case ({exc})") from exc
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicated case ids")
    return cases
