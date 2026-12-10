import csv
from dataclasses import replace

import pytest

from bakeoff.cli import main
from bakeoff.config import ConfigError, load_config, parse_config
from bakeoff.report import CSV_COLUMNS, write_outputs
from bakeoff.runner import run_bakeoff

from .conftest import ROOT


@pytest.fixture
def small_config(config, tmp_path):
    return replace(config, repetitions=2, bootstrap_samples=500, output_dir=tmp_path)


def test_run_writes_report_and_csv(small_config, tmp_path):
    result = run_bakeoff(small_config)
    report_path, csv_path = write_outputs(result)

    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == CSV_COLUMNS
    assert len(rows) == 36 * 3 * 2  # cases x models x repetitions
    assert {row["model"] for row in rows} == {"modelo-a", "modelo-b", "modelo-c"}
    assert all(0.0 <= float(row["score"]) <= 1.0 for row in rows)

    report = report_path.read_text(encoding="utf-8")
    for section in ("## Decisão", "## Resumo por modelo", "## Diferença pareada",
                    "## Qualidade por categoria", "Tabela de preços fictícia"):
        assert section in report
    assert f"**Escolhido: {result.decision.chosen}.**" in report
    assert "—" not in report and "–" not in report


def test_fake_profiles_rank_as_designed(small_config):
    result = run_bakeoff(small_config)
    quality = {s.name: s.quality for s in result.summaries}
    cost = {s.name: s.cost_per_case for s in result.summaries}
    assert quality["modelo-a"] > quality["modelo-c"]
    assert cost["modelo-a"] > cost["modelo-b"] > cost["modelo-c"]
    links = {s.name: s.invented_link_answers for s in result.summaries}
    assert links["modelo-a"] == links["modelo-b"] == 0
    assert result.decision.chosen != "modelo-c"


def test_same_seed_produces_identical_outputs(small_config, tmp_path):
    first = write_outputs(run_bakeoff(small_config), tmp_path / "um")
    second = write_outputs(run_bakeoff(small_config), tmp_path / "dois")
    for a, b in zip(first, second):
        assert a.read_bytes() == b.read_bytes()


def test_cli_run(tmp_path, capsys):
    code = main([
        "run", "--config", str(ROOT / "config.toml"), "--out", str(tmp_path),
        "--repetitions", "1",
    ])
    assert code == 0
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "results.csv").is_file()
    assert "Modelo escolhido" in capsys.readouterr().out


def test_cli_reports_missing_real_provider_settings(tmp_path, capsys):
    config_text = (ROOT / "config.toml").read_text(encoding="utf-8")
    config_text = config_text.replace(
        'models = ["modelo-a", "modelo-b", "modelo-c"]', 'models = ["modelo-a", "real-1"]'
    ).replace('cases = "data/cases.jsonl"', f'cases = "{(ROOT / "data" / "cases.jsonl").as_posix()}"'
    ).replace('system_prompt = "prompts/system.txt"',
              f'system_prompt = "{(ROOT / "prompts" / "system.txt").as_posix()}"')
    config_text += (
        '\n[models.real-1]\nprovider = "openai_compatible"\nremote_name = "x"\n'
        '\n[pricing.real-1]\ninput_per_million = 1.0\noutput_per_million = 1.0\n'
    )
    path = tmp_path / "config.toml"
    path.write_text(config_text, encoding="utf-8")
    assert main(["run", "--config", str(path), "--out", str(tmp_path / "out")]) == 2
    assert "LLM_BASE_URL" in capsys.readouterr().err


def test_judge_needs_a_real_provider(tmp_path):
    raw = {
        "run": {"models": ["m"]},
        "models": {"m": {"provider": "fake"}},
        "pricing": {"m": {"input_per_million": 1, "output_per_million": 1}},
        "judge": {"enabled": True, "model": "m"},
    }
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "system.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError):
        parse_config(raw, base_dir=tmp_path)


def test_missing_pricing_is_a_config_error(tmp_path):
    raw = {"run": {"models": ["m"]}, "models": {"m": {"provider": "fake"}}}
    with pytest.raises(ConfigError):
        parse_config(raw, base_dir=tmp_path)


def test_readme_excerpt_matches_the_offline_run(config, tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Exemplo de relatório", 1)[1].split("\n## ", 1)[0]
    excerpt = [line for line in section.splitlines() if line.startswith(("|", "**Escolhido"))]
    assert excerpt

    report_path, _ = write_outputs(run_bakeoff(config), tmp_path)
    report_lines = set(report_path.read_text(encoding="utf-8").splitlines())
    assert [line for line in excerpt if line not in report_lines] == []


def test_readme_has_no_dashes_used_as_punctuation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "—" not in readme and "–" not in readme


def test_load_config_resolves_paths_from_the_config_folder():
    config = load_config(ROOT / "config.toml")
    assert config.cases_path == ROOT / "data" / "cases.jsonl"
    assert not config.uses_real_provider
