from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from skills_evaluator.evaluator import top_failure_modes
from skills_evaluator.models import ConditionName, EvaluationResult, SkillArtifact, TaskDataset


def render_markdown_report(
    result: EvaluationResult,
    skill: SkillArtifact,
    dataset: TaskDataset,
    model_name: str = "unspecified",
) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    split_counts = Counter(task.split.value for task in dataset.tasks)

    lines: list[str] = []
    lines.append("# Skill Evaluation Report")
    lines.append("")
    lines.append(f"_Generated: {now}_")
    lines.append("")

    lines.append("## Identity")
    lines.append(f"- Skill: `{skill.name}`")
    lines.append(f"- Description: {skill.description}")
    lines.append(f"- Model/harness: `{model_name}`")
    lines.append(f"- Artifact size: {skill.line_count} lines (~{skill.token_estimate} tokens)")
    lines.append(f"- Support files: {len(skill.support_files)}")
    lines.append("")

    lines.append("## Dataset")
    lines.append(
        "- Train/Val/Test: "
        f"{split_counts.get('train', 0)} / "
        f"{split_counts.get('validation', 0)} / "
        f"{split_counts.get('test', 0)}"
    )
    positives = sum(1 for task in dataset.tasks if task.should_activate)
    negatives = len(dataset.tasks) - positives
    lines.append(f"- Positive vs negative tasks: {positives} / {negatives}")
    lines.append("")

    lines.append("## Condition Results")
    lines.append("| Condition | Pass rate | Avg cost | Avg latency | Precision | Recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for condition in [
        ConditionName.BASELINE,
        ConditionName.SELECTOR,
        ConditionName.ORACLE_REAL,
        ConditionName.ORACLE_SHAM,
        ConditionName.FORCED_NEGATIVE,
        ConditionName.AUTO_REAL,
    ]:
        summary = result.conditions.get(condition)
        if summary is None:
            continue
        precision = (
            "-" if summary.activation_precision is None else f"{summary.activation_precision:.2f}"
        )
        recall = "-" if summary.activation_recall is None else f"{summary.activation_recall:.2f}"
        lines.append(
            "| "
            f"{condition.value} | "
            f"{summary.pass_rate:.3f} | "
            f"${summary.avg_cost_usd:.4f} | "
            f"{summary.avg_latency_s:.2f}s | "
            f"{precision} | "
            f"{recall} |"
        )
    lines.append("")

    derived = result.derived
    lines.append("## Derived Effects")
    lines.append(f"- Net gain vs baseline: {derived.net_gain:+.3f}")
    lines.append(f"- Selection gap to oracle: {derived.selection_gap:+.3f}")
    lines.append(f"- Content gain vs sham: {derived.content_gain:+.3f}")
    lines.append(f"- Misfire harm on negatives: {derived.misfire_harm:+.3f}")
    lines.append(f"- Cost delta: {derived.cost_delta:+.2%}")
    lines.append(f"- Latency delta: {derived.latency_delta:+.2%}")
    lines.append(f"- Extra prompt tokens: {derived.extra_prompt_tokens:+.1f}")
    lines.append("")

    lines.append("## Failure Modes")
    top_modes = top_failure_modes(result)
    if not top_modes:
        lines.append("- None")
    else:
        for name, count in top_modes:
            lines.append(f"- {name}: {count}")
    lines.append("")

    lines.append("## Recommendation")
    lines.append(f"- Verdict: **{result.verdict.value}**")
    if result.verdict_reasons:
        for reason in result.verdict_reasons:
            lines.append(f"- {reason}")
    else:
        lines.append("- No explicit reasons recorded.")

    return "\n".join(lines).strip() + "\n"


def write_markdown_report(
    result: EvaluationResult,
    skill: SkillArtifact,
    dataset: TaskDataset,
    out_path: Path,
    model_name: str = "unspecified",
) -> None:
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = render_markdown_report(
        result=result, skill=skill, dataset=dataset, model_name=model_name
    )
    out_path.write_text(report, encoding="utf-8")
