from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from skills_evaluator.evaluator import SkillEvaluator
from skills_evaluator.harness import HeuristicHarness, ReplayHarness
from skills_evaluator.linting import lint_skill_artifact
from skills_evaluator.optimize import SkillOptimizer
from skills_evaluator.placebo import build_placebo_skill
from skills_evaluator.reporting import write_markdown_report
from skills_evaluator.skill_artifact import load_skill_artifact, write_skill_artifact
from skills_evaluator.task_dataset import load_task_dataset

app = typer.Typer(
    help="Evaluate and optimize agent skills with lightweight DSPy/GEPA-friendly loops."
)
console = Console()


def _resolve_tasks_file(skill_dir: Path, tasks_file: Path | None) -> Path:
    if tasks_file is not None:
        return tasks_file

    default_tasks_file = skill_dir.resolve() / "evals" / "tasks.yaml"
    if default_tasks_file.exists():
        return default_tasks_file

    raise typer.BadParameter(
        "Task dataset not found. Pass --tasks-file or add evals/tasks.yaml under --skill-dir."
    )


def _resolve_harness(kind: str, replay_file: Path | None, seed: int):
    if kind == "heuristic":
        return HeuristicHarness(seed=seed)
    if kind == "replay":
        if replay_file is None:
            raise typer.BadParameter("--replay-file is required for replay harness")
        return ReplayHarness.from_jsonl(replay_file)
    raise typer.BadParameter(f"Unsupported harness kind: {kind}")


@app.command("lint-skill")
def lint_skill(
    skill_dir: Annotated[Path, typer.Option(help="Directory containing SKILL.md")],
) -> None:
    skill = load_skill_artifact(skill_dir)
    issues = lint_skill_artifact(skill)

    if not issues:
        console.print("[green]No lint issues found.[/green]")
        return

    table = Table(title=f"Lint issues for {skill.name}")
    table.add_column("Severity")
    table.add_column("Code")
    table.add_column("Message")
    table.add_column("Hint")

    for issue in issues:
        table.add_row(issue.severity.value, issue.code, issue.message, issue.hint or "")

    console.print(table)
    raise typer.Exit(code=1 if any(issue.severity.value == "error" for issue in issues) else 0)


@app.command("make-placebo")
def make_placebo(
    skill_dir: Annotated[Path, typer.Option(help="Directory containing SKILL.md")],
    out_dir: Annotated[Path, typer.Option(help="Output directory for placebo skill")],
) -> None:
    skill = load_skill_artifact(skill_dir)
    placebo = build_placebo_skill(skill)
    write_skill_artifact(placebo, out_dir)
    console.print(f"Wrote placebo skill to {out_dir}")


@app.command("evaluate")
def evaluate(
    skill_dir: Annotated[Path, typer.Option(help="Directory containing SKILL.md")],
    report_file: Annotated[Path, typer.Option(help="Markdown report output path")],
    tasks_file: Annotated[
        Path | None,
        typer.Option(help="Task dataset JSON/YAML file (defaults to <skill-dir>/evals/tasks.yaml)"),
    ] = None,
    json_file: Annotated[Path | None, typer.Option(help="Optional JSON output path")] = None,
    harness: Annotated[str, typer.Option(help="Harness: heuristic|replay")] = "heuristic",
    replay_file: Annotated[
        Path | None, typer.Option(help="Replay JSONL file for replay harness")
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed for heuristic harness")] = 0,
) -> None:
    skill = load_skill_artifact(skill_dir)
    tasks_file = _resolve_tasks_file(skill_dir, tasks_file)
    dataset = load_task_dataset(tasks_file)

    harness_impl = _resolve_harness(kind=harness, replay_file=replay_file, seed=seed)
    evaluator = SkillEvaluator(harness=harness_impl)
    result = evaluator.evaluate(skill=skill, dataset=dataset)

    write_markdown_report(result=result, skill=skill, dataset=dataset, out_path=report_file)

    if json_file is not None:
        json_file = json_file.resolve()
        json_file.parent.mkdir(parents=True, exist_ok=True)
        json_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    table = Table(title="Evaluation summary")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Verdict", result.verdict.value)
    table.add_row("Net gain", f"{result.derived.net_gain:+.3f}")
    table.add_row("Content gain", f"{result.derived.content_gain:+.3f}")
    table.add_row("Selection gap", f"{result.derived.selection_gap:+.3f}")
    table.add_row("Cost delta", f"{result.derived.cost_delta:+.2%}")
    table.add_row("Latency delta", f"{result.derived.latency_delta:+.2%}")
    console.print(table)
    console.print(f"Report written to {report_file}")


@app.command("optimize")
def optimize(
    skill_dir: Annotated[Path, typer.Option(help="Directory containing SKILL.md")],
    out_dir: Annotated[Path, typer.Option(help="Directory to write optimized skill")],
    report_file: Annotated[Path, typer.Option(help="Markdown report output path")],
    tasks_file: Annotated[
        Path | None,
        typer.Option(help="Task dataset JSON/YAML file (defaults to <skill-dir>/evals/tasks.yaml)"),
    ] = None,
    backend: Annotated[str, typer.Option(help="Optimizer backend: local|gepa")] = "local",
    gepa_reflection_model: Annotated[
        str | None,
        typer.Option(help="Reflection model for GEPA backend, e.g. openai/gpt-5.1"),
    ] = None,
    harness: Annotated[str, typer.Option(help="Harness: heuristic|replay")] = "heuristic",
    replay_file: Annotated[
        Path | None, typer.Option(help="Replay JSONL file for replay harness")
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed for heuristic harness")] = 0,
) -> None:
    skill = load_skill_artifact(skill_dir)
    tasks_file = _resolve_tasks_file(skill_dir, tasks_file)
    dataset = load_task_dataset(tasks_file)

    harness_impl = _resolve_harness(kind=harness, replay_file=replay_file, seed=seed)
    evaluator = SkillEvaluator(harness=harness_impl)
    optimizer = SkillOptimizer(
        evaluator=evaluator,
        backend=backend,
        gepa_reflection_model=gepa_reflection_model,
    )

    result = optimizer.optimize(skill=skill, dataset=dataset)

    write_skill_artifact(result.best_skill, out_dir)
    write_markdown_report(
        result=result.best, skill=result.best_skill, dataset=dataset, out_path=report_file
    )

    lineage_path = out_dir / "optimization_lineage.json"
    lineage_path.write_text(
        json.dumps(
            [candidate.model_dump(mode="json") for candidate in result.candidates], indent=2
        ),
        encoding="utf-8",
    )

    console.print(f"Optimized skill written to {out_dir}")
    console.print(f"Report written to {report_file}")
    console.print(f"Lineage written to {lineage_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
