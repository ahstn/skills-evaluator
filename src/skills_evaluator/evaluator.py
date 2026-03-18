from __future__ import annotations

from collections.abc import Iterable

from skills_evaluator.harness import AgentHarness
from skills_evaluator.metrics import aggregate_all, failure_bucket_counts
from skills_evaluator.models import (
    ConditionName,
    EvaluateConfig,
    EvaluationResult,
    HarnessRequest,
    SkillArtifact,
    TaskDataset,
    TaskRunRow,
    classify_activation_error,
)
from skills_evaluator.placebo import build_placebo_skill


class SkillEvaluator:
    def __init__(self, harness: AgentHarness):
        self.harness = harness

    def evaluate(
        self,
        skill: SkillArtifact,
        dataset: TaskDataset,
        config: EvaluateConfig | None = None,
        placebo_skill: SkillArtifact | None = None,
        distractor_skills: list[SkillArtifact] | None = None,
    ) -> EvaluationResult:
        config = config or EvaluateConfig()
        placebo = placebo_skill or build_placebo_skill(skill)
        distractors = distractor_skills or []

        rows = self._run_matrix(
            skill=skill,
            placebo=placebo,
            dataset=dataset,
            conditions=config.conditions,
            include_splits=config.include_splits,
            distractor_skills=distractors,
        )

        conditions, derived, verdict, reasons = aggregate_all(rows, config)

        return EvaluationResult(
            skill_name=skill.name,
            conditions=conditions,
            derived=derived,
            verdict=verdict,
            verdict_reasons=reasons,
            rows=rows,
        )

    def _run_matrix(
        self,
        skill: SkillArtifact,
        placebo: SkillArtifact,
        dataset: TaskDataset,
        conditions: Iterable[ConditionName],
        include_splits: Iterable,
        distractor_skills: list[SkillArtifact],
    ) -> list[TaskRunRow]:
        rows: list[TaskRunRow] = []
        split_set = set(include_splits)

        for task in dataset.tasks:
            if task.split not in split_set:
                continue

            for condition in conditions:
                request = HarnessRequest(
                    task=task,
                    condition=condition,
                    candidate_skill=skill,
                    placebo_skill=placebo,
                    distractor_skills=distractor_skills,
                )
                result = self.harness.run(request)
                activation_error = classify_activation_error(
                    should_activate=task.should_activate,
                    activation_actual=result.activation_actual,
                )

                row = TaskRunRow(
                    task_id=task.id,
                    split=task.split,
                    family=task.family,
                    condition=condition,
                    passed=result.passed,
                    should_activate=task.should_activate,
                    activation_actual=result.activation_actual,
                    activation_error_type=activation_error,
                    selected_skill_names=result.selected_skill_names,
                    cost_usd=result.cost_usd,
                    latency_s=result.latency_s,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    tool_calls=result.tool_calls,
                    unnecessary_tool_calls=result.unnecessary_tool_calls,
                    failure_bucket=result.failure_bucket,
                    trace_summary=result.trace_summary,
                    feedback_text=result.feedback_text,
                    output_summary=result.output_summary,
                    skill_sections_read=result.skill_sections_read,
                    support_files_read=result.support_files_read,
                    files_read=result.files_read,
                    semantic_drift_flag=result.semantic_drift_flag,
                )
                rows.append(row)

        return rows


def top_failure_modes(result: EvaluationResult, limit: int = 5) -> list[tuple[str, int]]:
    counts = failure_bucket_counts(result.rows)
    return list(counts.items())[:limit]
