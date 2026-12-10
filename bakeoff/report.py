"""Write out/results.csv (one row per call) and out/report.md (tables and decision)."""

from __future__ import annotations

import csv
from pathlib import Path

from bakeoff.decision import fmt
from bakeoff.evaluators import CHECKS
from bakeoff.runner import Record, RunResult

CATEGORY_LABELS = {
    "troca": "Troca",
    "garantia": "Garantia",
    "prazo_entrega": "Prazo de entrega",
    "duvida_tecnica": "Dúvida técnica",
    "fora_de_escopo": "Fora de escopo",
    "dado_de_terceiro": "Dado de outro cliente",
}
CHECK_LABELS = {
    "facts": "Fatos",
    "no_forbidden": "Sem afirmação proibida",
    "links": "Links",
    "tool": "Ferramenta",
    "refusal": "Recusa",
}
CSV_COLUMNS = [
    "model", "case_id", "category", "repetition", "score", *CHECKS, "failed", "error",
    "refused", "missing_facts", "forbidden_found", "invented_links", "tools_called",
    "input_tokens", "output_tokens", "cost", "latency_ms", "judge_score", "response",
]


def write_outputs(result: RunResult, output_dir: Path | None = None) -> tuple[Path, Path]:
    output_dir = Path(output_dir or result.config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    report_path = output_dir / "report.md"
    write_results_csv(csv_path, result.records)
    report_path.write_text(render_report(result), encoding="utf-8", newline="\n")
    return report_path, csv_path


def write_results_csv(path: Path, records: list[Record]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for r in records:
            ev, resp = r.evaluation, r.response
            writer.writerow([
                r.model, r.case.id, r.case.category, r.repetition + 1, f"{ev.score:.4f}",
                *(f"{ev.checks[c]:.4f}" for c in CHECKS),
                int(ev.failed), resp.error or "", int(ev.refused),
                " | ".join(ev.missing_facts), " | ".join(ev.forbidden_found),
                " | ".join(ev.invented), " | ".join(resp.tools_called),
                resp.input_tokens, resp.output_tokens, f"{r.cost:.8f}",
                f"{resp.latency_ms:.1f}",
                "" if r.judge_score is None else f"{r.judge_score:.4f}",
                resp.text,
            ])


def _int(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _reading(low: float, high: float) -> str:
    if high < 0:
        return "significativamente pior"
    if low > 0:
        return "significativamente melhor"
    return "diferença não significativa"


def render_report(result: RunResult) -> str:
    config = result.config
    summaries = result.summaries
    decision = result.decision
    names = [s.name for s in summaries]
    currency = config.currency
    all_fake = all(spec.provider == "fake" for spec in config.models)
    categories = list(dict.fromkeys(case.category for case in result.cases))

    lines = ["# Relatório do bake-off", ""]
    if all_fake:
        lines.append("Modelos simulados, determinísticos por semente. Os números não descrevem nenhum modelo real.")
    else:
        lines.append("Inclui modelo(s) real(is) por API compatível com OpenAI.")
    lines += [
        f"{config.pricing_label}",
        "",
        f"- Casos: {len(result.cases)} em {len(categories)} categorias",
        f"- Repetições: {config.repetitions} por caso e modelo ({len(result.records)} chamadas no total)",
        f"- Semente: {config.seed}; temperatura: {fmt(config.temperature, 1)}",
        "- Mesmo prompt de sistema, mesmos casos e mesma ordem para todos os modelos",
        "",
        "## Decisão",
        "",
    ]
    if decision.chosen:
        lines.append(f"**Escolhido: {decision.chosen}.**")
    else:
        lines.append("**Nenhum modelo cumpre a regra.** Revise os modelos ou a regra antes de decidir.")
    lines += ["", f"Regra: {decision.rule_text}", ""]

    cost_by_name = {s.name: s for s in summaries}
    verdict_rows = []
    for verdict in decision.verdicts:
        if verdict.name == decision.chosen:
            reason = "escolhido: o mais barato entre os elegíveis"
        elif verdict.eligible:
            reason = "elegível, mas custa mais"
        else:
            reason = "; ".join(verdict.reasons)
        verdict_rows.append([
            verdict.name,
            "sim" if verdict.eligible else "não",
            fmt(cost_by_name[verdict.name].cost_per_1000, 2),
            reason,
        ])
    lines += _table(["Modelo", "Elegível", f"Custo por 1.000 conversas ({currency})", "Motivo"], verdict_rows)

    lines += ["", "## Resumo por modelo", ""]
    header = [
        "Modelo", "Qualidade média", "Falhas", "Respostas com link inventado",
        f"Custo por caso ({currency})", f"Custo por 1.000 conversas ({currency})",
        "Latência p50 (ms)", "Latência p95 (ms)",
    ]
    if any(s.judge is not None for s in summaries):
        header.append("Nota do juiz")
    rows = []
    for s in summaries:
        row = [
            s.name, fmt(s.quality), f"{fmt(s.failure_rate * 100, 1)}%",
            str(s.invented_link_answers), fmt(s.cost_per_case, 5), fmt(s.cost_per_1000, 2),
            _int(s.latency_p50), _int(s.latency_p95),
        ]
        if len(header) > 8:
            row.append("" if s.judge is None else fmt(s.judge))
        rows.append(row)
    lines += _table(header, rows)

    lines += [
        "",
        f"## Diferença pareada para o melhor modelo ({result.best})",
        "",
        f"IC de {fmt(config.confidence * 100, 0)}% por bootstrap pareado sobre os "
        f"{len(result.cases)} casos ({config.bootstrap_samples} reamostragens). "
        "Cada caso entra com a média das suas repetições.",
        "",
    ]
    rows = []
    for name in names:
        if name == result.best:
            continue
        diff = result.differences[name]
        rows.append([
            name, fmt(diff.mean), f"[{fmt(diff.low)}; {fmt(diff.high)}]", _reading(diff.low, diff.high)
        ])
    lines += _table(["Modelo", "Diferença média", "IC 95%", "Leitura"], rows)

    lines += ["", "## Qualidade por categoria", ""]
    rows = [
        [CATEGORY_LABELS.get(cat, cat), *(fmt(s.quality_by_category.get(cat, 0.0)) for s in summaries)]
        for cat in categories
    ]
    lines += _table(["Categoria", *names], rows)

    lines += ["", "## Nota média por critério (respostas sem falha)", ""]
    rows = [[s.name, *(fmt(s.checks[c]) for c in CHECKS)] for s in summaries]
    lines += _table(["Modelo", *(CHECK_LABELS[c] for c in CHECKS)], rows)

    weights = config.weights.as_dict()
    lines += [
        "",
        "## Como ler",
        "",
        "- Nota por caso de 0 a 1, média ponderada dos critérios com os pesos "
        + ", ".join(f"{CHECK_LABELS[c].lower()} {fmt(weights[c], 2)}" for c in CHECKS)
        + ". Falhas contam como 0.",
        "- Custo: tokens de entrada e saída vezes a tabela de preços. Chamadas com falha não são cobradas.",
        "- Projeção: uma conversa equivale a um caso (uma pergunta e, se houver, a volta da ferramenta).",
        "- Latência: só chamadas sem falha.",
        "- Detalhe por chamada em `results.csv`.",
        "",
    ]
    return "\n".join(lines)
