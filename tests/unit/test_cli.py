"""Tests for the Ragas CLI module."""

from io import StringIO

from rich.console import Console
from typer.testing import CliRunner

from ragas.cli import (
    NOT_MEASURED,
    app,
    calculate_aggregated_metrics,
    create_categorical_metrics_table,
    create_numerical_metrics_table,
    separate_metrics_by_type,
)


def test_cli_help():
    """Test that the CLI help command works."""
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Ragas CLI for running LLM evaluations" in result.stdout


def test_hello_world_help():
    """Test that the hello-world help command works."""
    runner = CliRunner()
    result = runner.invoke(app, ["hello-world", "--help"])
    assert result.exit_code == 0
    assert "Directory to run the hello world example in" in result.stdout


def test_evals_help():
    """Test that the evals help command works."""
    runner = CliRunner()
    result = runner.invoke(app, ["evals", "--help"])
    assert result.exit_code == 0
    assert "Run evaluations on a dataset" in result.stdout


def test_quickstart_help():
    """Test that the quickstart help command works."""
    runner = CliRunner()
    result = runner.invoke(app, ["quickstart", "--help"])
    assert result.exit_code == 0
    assert "Clone a complete example project" in result.stdout


def test_quickstart_list_templates():
    """Test that quickstart lists available templates when no template is specified."""
    runner = CliRunner()
    result = runner.invoke(app, ["quickstart"])
    assert result.exit_code == 0
    assert "Available Ragas Quickstart Templates" in result.stdout
    assert "rag_eval" in result.stdout
    # Note: Other templates (agent_evals, benchmark_llm, etc.) are currently hidden
    # as they are not yet fully implemented. Only rag_eval is available.


def test_quickstart_invalid_template():
    """Test that quickstart fails gracefully with an invalid template."""
    runner = CliRunner()
    result = runner.invoke(app, ["quickstart", "invalid_template"])
    assert result.exit_code == 1
    assert "Unknown template" in result.stdout


def test_quickstart_creates_project(tmp_path):
    """Test that quickstart creates a project structure."""
    runner = CliRunner()
    result = runner.invoke(app, ["quickstart", "rag_eval", "-o", str(tmp_path)])

    # Check exit code
    assert result.exit_code == 0, f"Command failed with output: {result.stdout}"

    # Check success message
    assert "Created RAG Evaluation project" in result.stdout

    # Check that the directory was created
    project_dir = tmp_path / "rag_eval"
    assert project_dir.exists()

    # Check that README exists
    assert (project_dir / "README.md").exists()

    # Check that evals directory structure was created
    evals_dir = project_dir / "evals"
    assert evals_dir.exists(), "evals/ directory should exist"
    assert (evals_dir / "datasets").exists(), "evals/datasets/ should exist"
    assert (evals_dir / "experiments").exists(), "evals/experiments/ should exist"
    assert (evals_dir / "logs").exists(), "evals/logs/ should exist"


def _render_table(table) -> str:
    buf = StringIO()
    Console(file=buf, force_terminal=False, width=120).print(table)
    return buf.getvalue()


def test_calculate_aggregated_metrics_distinguishes_unmeasured_from_zero():
    """All-None or empty scores become NOT_MEASURED while real zeros stay 0.0."""
    agg = calculate_aggregated_metrics(
        {
            "unmeasured_all_none": [None, None],
            "unmeasured_empty": [],
            "measured_zero": [0.0, 0.0],
            "measured_partial": [None, 0.5],
        }
    )

    assert agg["unmeasured_all_none"]["score"] is NOT_MEASURED
    assert agg["unmeasured_empty"]["score"] is NOT_MEASURED
    assert agg["measured_zero"]["score"] == 0.0
    assert agg["measured_partial"]["score"] == 0.5


def test_separate_metrics_by_type_preserves_not_measured_sentinel():
    """Missing or None scores never collapse to 0 across current and baseline."""
    current = {
        "missing_score_key": {},
        "none_score": {"score": None},
        "new_metric": {"score": 0.8},
        "measured_zero": {"score": 0},
        "categorical_new": {"score": {"pass": 3}},
    }
    baseline = {
        "missing_score_key": {"score": 0.9},
        "none_score": {"score": 0.5},
        "disappeared_metric": {"score": 0.75},
        "measured_zero": {"score": 0.4},
        "categorical_new": {},
    }

    numeric, categorical = separate_metrics_by_type(current, baseline)

    assert numeric["missing_score_key"]["current"] is NOT_MEASURED
    assert numeric["missing_score_key"]["baseline"] == 0.9
    assert numeric["none_score"]["current"] is NOT_MEASURED
    assert numeric["none_score"]["baseline"] == 0.5
    assert numeric["new_metric"] == {"current": 0.8, "baseline": NOT_MEASURED}
    assert numeric["disappeared_metric"] == {"current": NOT_MEASURED, "baseline": 0.75}
    assert numeric["measured_zero"] == {"current": 0, "baseline": 0.4}
    assert categorical["categorical_new"] == {
        "current": {"pass": 3},
        "baseline": NOT_MEASURED,
    }


def test_numerical_metrics_table_does_not_gate_unmeasured_as_zero():
    """Unmeasured metrics render N/A instead of fake pass/fail regressions."""
    numeric, _ = separate_metrics_by_type(
        current_metrics={
            "dropped_metric": {},
            "new_metric": {"score": 0.85},
            "real_zero": {"score": 0.0},
        },
        baseline_metrics={
            "dropped_metric": {"score": 0.90},
            "real_zero": {"score": 0.50},
        },
    )

    rendered = _render_table(create_numerical_metrics_table(numeric, has_baseline=True))

    lines = {line.strip(): line for line in rendered.splitlines() if line.strip()}
    dropped_line = next(v for k, v in lines.items() if "dropped metric" in k)
    new_line = next(v for k, v in lines.items() if "new metric" in k)
    zero_line = next(v for k, v in lines.items() if "real zero" in k)

    assert "N/A" in dropped_line
    assert "0.900" in dropped_line
    assert "n/a" in dropped_line
    assert "fail" not in dropped_line

    assert "0.850" in new_line
    assert "N/A" in new_line
    assert "n/a" in new_line
    assert "pass" not in new_line

    assert "0.000" in zero_line
    assert "0.500" in zero_line
    assert "fail" in zero_line

    single_run_rendered = _render_table(
        create_numerical_metrics_table(
            {
                "missing_metric": {"current": NOT_MEASURED},
                "zero_metric": {"current": 0},
            },
            has_baseline=False,
        )
    )
    assert "N/A" in single_run_rendered
    assert "0.000" in single_run_rendered


def test_categorical_metrics_table_handles_unmeasured_side():
    """Categorical table renders N/A cleanly when one side is unmeasured."""
    _, categorical = separate_metrics_by_type(
        current_metrics={"label_dist": {"score": {"good": 2}}},
        baseline_metrics={"other": {"score": 1.0}},
    )

    rendered = _render_table(
        create_categorical_metrics_table(categorical, has_baseline=True)
    )
    assert "label dist" in rendered
    assert "good" in rendered
    assert "N/A" in rendered


if __name__ == "__main__":
    print("Running CLI tests...")
    test_cli_help()
    print("✓ CLI help test passed")
    test_hello_world_help()
    print("✓ Hello world help test passed")
    test_evals_help()
    print("✓ Evals help test passed")
    test_quickstart_help()
    print("✓ Quickstart help test passed")
    test_quickstart_list_templates()
    print("✓ Quickstart list templates test passed")
    test_quickstart_invalid_template()
    print("✓ Quickstart invalid template test passed")
    print("All CLI tests passed!")
