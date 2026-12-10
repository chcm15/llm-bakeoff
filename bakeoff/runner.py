"""Run every model on every case under the same conditions, then summarize."""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from bakeoff.cases import Case, load_cases
from bakeoff.config import Config
from bakeoff.cost import call_cost, projected_cost
from bakeoff.decision import Candidate, Decision, decide
from bakeoff.evaluators import CHECKS, Evaluation, evaluate
from bakeoff.llm import ChatModel, CompletionRequest, ModelResponse, build_model
from bakeoff.stats import PairedDifference, derive_seed, paired_bootstrap, percentile


@dataclass
class Record:
    model: str
    case: Case
    repetition: int
    response: ModelResponse
    evaluation: Evaluation
    cost: float
    judge_score: float | None = None


@dataclass
class ModelSummary:
    name: str
    calls: int
    failures: int
    quality: float
    quality_by_category: dict[str, float]
    checks: dict[str, float]
    invented_link_answers: int
    cost_per_case: float
    cost_per_1000: float
    latency_p50: float
    latency_p95: float
    judge: float | None
    per_case: dict[str, float] = field(repr=False, default_factory=dict)

    @property
    def failure_rate(self) -> float:
        return self.failures / self.calls if self.calls else 0.0


@dataclass
class RunResult:
    config: Config
    cases: list[Case]
    records: list[Record]
    summaries: list[ModelSummary]
    best: str
    differences: dict[str, PairedDifference]
    decision: Decision


def run_bakeoff(config: Config, models: list[ChatModel] | None = None, judge=None) -> RunResult:
    cases = load_cases(config.cases_path)
    models = models if models is not None else [build_model(spec) for spec in config.models]
    records = execute(config, cases, models, judge)
    return analyze(config, cases, records)


def execute(config: Config, cases: list[Case], models: list[ChatModel], judge=None) -> list[Record]:
    """Interleave models per case so that every model sees the same conditions."""
    records = []
    for repetition in range(config.repetitions):
        for case in cases:
            request = CompletionRequest(
                system_prompt=config.system_prompt,
                case=case,
                temperature=config.temperature,
                max_output_tokens=config.max_output_tokens,
                seed=derive_seed(config.seed, case.id, repetition),
            )
            for model in models:
                response = model.complete(request)
                evaluation = evaluate(case, response, config.weights, config.refusal_markers)
                cost = 0.0 if response.failed else call_cost(
                    response.input_tokens, response.output_tokens, config.pricing[model.name]
                )
                judge_score = None
                if judge is not None and not response.failed:
                    judge_score = judge.score(case, response.text)
                records.append(
                    Record(model.name, case, repetition, response, evaluation, cost, judge_score)
                )
    return records


def summarize_model(name: str, records: list[Record]) -> ModelSummary:
    ok = [r for r in records if not r.response.failed]
    by_category = defaultdict(list)
    by_case = defaultdict(list)
    for record in records:
        by_category[record.case.category].append(record.evaluation.score)
        by_case[record.case.id].append(record.evaluation.score)
    latencies = [r.response.latency_ms for r in ok]
    judged = [r.judge_score for r in ok if r.judge_score is not None]
    cost_per_case = statistics.fmean(r.cost for r in ok) if ok else 0.0
    return ModelSummary(
        name=name,
        calls=len(records),
        failures=len(records) - len(ok),
        quality=statistics.fmean(r.evaluation.score for r in records),
        quality_by_category={cat: statistics.fmean(v) for cat, v in by_category.items()},
        checks={
            check: statistics.fmean(r.evaluation.checks[check] for r in ok) if ok else 0.0
            for check in CHECKS
        },
        invented_link_answers=sum(1 for r in ok if r.evaluation.invented),
        cost_per_case=cost_per_case,
        cost_per_1000=projected_cost(cost_per_case),
        latency_p50=percentile(latencies, 50),
        latency_p95=percentile(latencies, 95),
        judge=statistics.fmean(judged) if judged else None,
        per_case={case_id: statistics.fmean(v) for case_id, v in by_case.items()},
    )


def analyze(config: Config, cases: list[Case], records: list[Record]) -> RunResult:
    names = list(dict.fromkeys(r.model for r in records))
    summaries = [summarize_model(n, [r for r in records if r.model == n]) for n in names]
    best = max(summaries, key=lambda s: (s.quality, -s.cost_per_case))

    # The unit of the bootstrap is the case: repetitions of the same case are
    # averaged first, because they are not independent observations.
    case_ids = [case.id for case in cases]
    differences = {}
    for summary in summaries:
        differences[summary.name] = paired_bootstrap(
            [summary.per_case[i] for i in case_ids],
            [best.per_case[i] for i in case_ids],
            samples=config.bootstrap_samples,
            confidence=config.confidence,
            seed=derive_seed(config.seed, "bootstrap", summary.name),
        )

    candidates = [
        Candidate(
            name=s.name,
            quality=s.quality,
            cost_per_case=s.cost_per_case,
            failure_rate=s.failure_rate,
            invented_links=s.invented_link_answers,
            diff_to_best=differences[s.name],
        )
        for s in summaries
    ]
    return RunResult(
        config=config,
        cases=cases,
        records=records,
        summaries=summaries,
        best=best.name,
        differences=differences,
        decision=decide(candidates, config.decision),
    )
