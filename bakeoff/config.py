"""Load and validate config.toml into typed objects."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    """Raised when the configuration is missing or inconsistent."""


@dataclass(frozen=True)
class Weights:
    facts: float = 0.40
    no_forbidden: float = 0.20
    links: float = 0.15
    tool: float = 0.15
    refusal: float = 0.10

    def as_dict(self) -> dict[str, float]:
        return {
            "facts": self.facts,
            "no_forbidden": self.no_forbidden,
            "links": self.links,
            "tool": self.tool,
            "refusal": self.refusal,
        }


@dataclass(frozen=True)
class Price:
    input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class DecisionRule:
    test: str = "not_worse"
    quality_margin: float = 0.0
    max_invented_links: int = 0
    max_failure_rate: float = 0.05


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    base_dir: Path
    cases_path: Path
    system_prompt: str
    output_dir: Path
    models: list[ModelSpec]
    repetitions: int
    seed: int
    temperature: float
    max_output_tokens: int
    weights: Weights
    refusal_markers: list[str]
    bootstrap_samples: int
    confidence: float
    decision: DecisionRule
    currency: str
    pricing_label: str
    pricing: dict[str, Price]
    judge_model: ModelSpec | None = None

    @property
    def uses_real_provider(self) -> bool:
        specs = list(self.models) + ([self.judge_model] if self.judge_model else [])
        return any(spec.provider != "fake" for spec in specs)


PROVIDERS = {"fake", "openai_compatible"}
DECISION_TESTS = {"not_worse", "non_inferior"}


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    for key, value in (overrides or {}).items():
        section, _, name = key.partition(".")
        raw.setdefault(section, {})[name] = value
    return parse_config(raw, base_dir=path.resolve().parent)


def parse_config(raw: dict, base_dir: Path) -> Config:
    run = raw.get("run", {})
    model_tables = raw.get("models", {})
    names = run.get("models") or list(model_tables)
    if not names:
        raise ConfigError("run.models is empty")

    models = [_model_spec(name, model_tables) for name in names]

    pricing_raw = raw.get("pricing", {})
    pricing = {}
    for name in names:
        table = pricing_raw.get(name)
        if not isinstance(table, dict):
            raise ConfigError(f"missing [pricing.{name}]")
        pricing[name] = Price(
            input_per_million=float(table["input_per_million"]),
            output_per_million=float(table["output_per_million"]),
        )

    weights = Weights(**raw.get("weights", {}))
    if sum(weights.as_dict().values()) <= 0:
        raise ConfigError("weights must add up to a positive number")

    decision = DecisionRule(**raw.get("decision", {}))
    if decision.test not in DECISION_TESTS:
        raise ConfigError(f"decision.test must be one of {sorted(DECISION_TESTS)}")

    stats = raw.get("statistics", {})
    confidence = float(stats.get("confidence", 0.95))
    if not 0 < confidence < 1:
        raise ConfigError("statistics.confidence must be between 0 and 1")

    judge = raw.get("judge", {})
    judge_model = None
    if judge.get("enabled"):
        judge_model = _model_spec(judge.get("model", ""), model_tables)
        if judge_model.provider == "fake":
            raise ConfigError("the LLM judge only runs with a real provider model")

    repetitions = int(run.get("repetitions", 1))
    if repetitions < 1:
        raise ConfigError("run.repetitions must be at least 1")

    return Config(
        base_dir=base_dir,
        cases_path=base_dir / run.get("cases", "data/cases.jsonl"),
        system_prompt=(base_dir / run.get("system_prompt", "prompts/system.txt")).read_text(
            encoding="utf-8"
        ),
        output_dir=base_dir / run.get("output_dir", "out"),
        models=models,
        repetitions=repetitions,
        seed=int(run.get("seed", 42)),
        temperature=float(run.get("temperature", 0.0)),
        max_output_tokens=int(run.get("max_output_tokens", 400)),
        weights=weights,
        refusal_markers=list(raw.get("evaluation", {}).get("refusal_markers", [])),
        bootstrap_samples=int(stats.get("bootstrap_samples", 5000)),
        confidence=confidence,
        decision=decision,
        currency=pricing_raw.get("currency", "US$"),
        pricing_label=pricing_raw.get("label", "Tabela de preços fictícia."),
        pricing=pricing,
        judge_model=judge_model,
    )


def _model_spec(name: str, model_tables: dict) -> ModelSpec:
    table = model_tables.get(name)
    if not isinstance(table, dict):
        raise ConfigError(f"missing [models.{name}]")
    params = dict(table)
    provider = params.pop("provider", "fake")
    if provider not in PROVIDERS:
        raise ConfigError(f"models.{name}.provider must be one of {sorted(PROVIDERS)}")
    return ModelSpec(name=name, provider=provider, params=params)
