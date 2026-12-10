"""Command line: python -m bakeoff run --config config.toml"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from bakeoff.config import ConfigError, load_config
from bakeoff.llm import build_model, load_env_file
from bakeoff.report import write_outputs
from bakeoff.runner import run_bakeoff


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bakeoff", description="Compara modelos de linguagem.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="roda o bake-off e grava out/report.md e out/results.csv")
    run.add_argument("--config", default="config.toml", help="arquivo de configuração TOML")
    run.add_argument("--out", help="pasta de saída (padrão: run.output_dir)")
    run.add_argument("--repetitions", type=int, help="sobrescreve run.repetitions")
    run.add_argument("--seed", type=int, help="sobrescreve run.seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        changes = {}
        if args.out:
            changes["output_dir"] = Path(args.out)
        if args.repetitions:
            changes["repetitions"] = args.repetitions
        if args.seed is not None:
            changes["seed"] = args.seed
        config = dataclasses.replace(config, **changes)

        judge = None
        if config.uses_real_provider:
            load_env_file(config.base_dir / ".env")
        if config.judge_model:
            from bakeoff.judge import LlmJudge

            judge = LlmJudge(build_model(config.judge_model), config.system_prompt)
        result = run_bakeoff(config, judge=judge)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2

    report_path, csv_path = write_outputs(result)
    chosen = result.decision.chosen or "nenhum"
    print(f"Modelo escolhido: {chosen} (melhor qualidade: {result.best})")
    for s in result.summaries:
        print(
            f"  {s.name}: qualidade {s.quality:.3f}, falhas {s.failure_rate:.1%}, "
            f"custo/1.000 {config.currency} {s.cost_per_1000:.2f}, p95 {s.latency_p95:.0f} ms"
        )
    print(f"Relatório: {report_path}")
    print(f"Resultados: {csv_path}")
    return 0
