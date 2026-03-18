from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

from skills_evaluator.models import (
    ConditionName,
    HarnessRequest,
    HarnessResult,
    SkillArtifact,
)


class AgentHarness(Protocol):
    def run(self, request: HarnessRequest) -> HarnessResult: ...


def _tokenize(text: str) -> set[str]:
    return {token for token in text.lower().replace("_", " ").split() if len(token) >= 4}


def _stable_float(seed_text: str) -> float:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    value = int(digest[:12], 16)
    return (value % 10_000_000) / 10_000_000


def _skill_specificity(skill: SkillArtifact | None) -> float:
    if skill is None:
        return 0.0
    desc_tokens = _tokenize(skill.description)
    body_tokens = _tokenize(skill.skill_md)
    unique = len(desc_tokens | body_tokens)
    length_penalty = max(1.0, skill.token_estimate / 2500)
    return min(1.0, (unique / 120.0) / length_penalty)


class HeuristicHarness:
    """Deterministic lightweight harness for cheap iteration.

    This is intentionally simple and intended for development loops when expensive
    agent trajectories are impractical. Swap this out for a real harness when running
    production evaluations.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def run(self, request: HarnessRequest) -> HarnessResult:
        task = request.task
        skill = request.candidate_skill
        placebo = request.placebo_skill

        active_skill = self._active_skill_for_condition(request.condition, skill, placebo)
        activation_actual = self._activation_for_condition(
            condition=request.condition,
            task_prompt=task.prompt,
            should_activate=task.should_activate,
            active_skill=active_skill,
            distractors=request.distractor_skills,
        )

        specificity = _skill_specificity(active_skill)
        baseline_success = float(task.metadata.get("baseline_success", 0.55))
        skill_boost = 0.18 + (0.18 * specificity)
        placebo_boost = 0.04
        token_drag = min(0.10, (active_skill.token_estimate / 10000.0) if active_skill else 0.0)

        pass_prob = baseline_success
        if activation_actual and task.should_activate:
            if request.condition == ConditionName.ORACLE_SHAM:
                pass_prob += placebo_boost
            else:
                pass_prob += skill_boost
        elif activation_actual and not task.should_activate:
            pass_prob -= 0.12 + token_drag

        # Selector-only mode scores routing correctness and keeps execution out of the signal.
        if request.condition == ConditionName.SELECTOR:
            pass_prob = 1.0 if activation_actual == task.should_activate else 0.0

        pass_prob = max(0.0, min(1.0, pass_prob))
        selected_name = active_skill.name if active_skill else "none"
        sample = _stable_float(f"{self.seed}|{task.id}|{request.condition.value}|{selected_name}")
        passed = sample <= pass_prob

        prompt_tokens = 350 + int(600 * (1.0 if active_skill else 0.0))
        completion_tokens = 120 if passed else 180
        tool_calls = 1 + (1 if activation_actual else 0) + (0 if passed else 1)
        unnecessary = 1 if activation_actual and not task.should_activate else 0
        latency_s = 1.8 + (0.8 * tool_calls) + (0.001 * prompt_tokens)
        cost_usd = ((prompt_tokens / 1_000_000) * 3.0) + ((completion_tokens / 1_000_000) * 12.0)

        feedback = ""
        failure_bucket = None
        if not passed:
            if activation_actual and not task.should_activate:
                failure_bucket = "false_trigger"
                feedback = "Skill was activated on a negative task and increased confusion."
            elif not activation_actual and task.should_activate:
                failure_bucket = "missed_activation"
                feedback = "Skill should have been selected but routing missed it."
            else:
                failure_bucket = "execution_error"
                feedback = "Execution path failed verifier checks."

        return HarnessResult(
            passed=passed,
            selected_skill_names=[active_skill.name] if activation_actual and active_skill else [],
            activation_actual=activation_actual,
            output_summary="passed" if passed else "failed",
            verifier_output="ok" if passed else "verification_failed",
            trace_summary=f"condition={request.condition.value}; activation={activation_actual}",
            feedback_text=feedback,
            failure_bucket=failure_bucket,
            tool_failures=[]
            if passed
            else (["verifier"] if failure_bucket == "execution_error" else []),
            files_read=[],
            skill_sections_read=["overview", "workflow"] if activation_actual else [],
            support_files_read=[],
            unnecessary_tool_calls=unnecessary,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost_usd, 6),
            latency_s=round(latency_s, 4),
            semantic_drift_flag=(failure_bucket == "execution_error" and activation_actual),
        )

    def _active_skill_for_condition(
        self,
        condition: ConditionName,
        skill: SkillArtifact | None,
        placebo: SkillArtifact | None,
    ) -> SkillArtifact | None:
        if condition in {ConditionName.BASELINE, ConditionName.SELECTOR}:
            return skill
        if condition == ConditionName.ORACLE_SHAM:
            return placebo
        return skill

    def _activation_for_condition(
        self,
        condition: ConditionName,
        task_prompt: str,
        should_activate: bool,
        active_skill: SkillArtifact | None,
        distractors: list[SkillArtifact],
    ) -> bool:
        if condition == ConditionName.BASELINE:
            return False
        if condition in {ConditionName.ORACLE_REAL, ConditionName.ORACLE_SHAM}:
            return should_activate
        if condition == ConditionName.FORCED_NEGATIVE:
            return True

        if active_skill is None:
            return False

        prompt_tokens = _tokenize(task_prompt)
        candidate_overlap = len(prompt_tokens & _tokenize(active_skill.description))
        distractor_overlap = max(
            [len(prompt_tokens & _tokenize(skill.description)) for skill in distractors],
            default=0,
        )

        margin = candidate_overlap - distractor_overlap
        threshold = 1 if condition == ConditionName.AUTO_REAL else 0
        return margin >= threshold


class ReplayHarness:
    """Replay previously captured runs from JSONL for reproducible evals."""

    def __init__(self, by_key: dict[tuple[str, ConditionName], HarnessResult]):
        self.by_key = by_key

    @classmethod
    def from_jsonl(cls, path: Path) -> ReplayHarness:
        rows = path.read_text(encoding="utf-8").splitlines()
        by_key: dict[tuple[str, ConditionName], HarnessResult] = {}
        for line in rows:
            if not line.strip():
                continue
            payload = json.loads(line)
            task_id = payload["task_id"]
            condition = ConditionName(payload["condition"])
            result = HarnessResult.model_validate(payload["result"])
            by_key[(task_id, condition)] = result
        return cls(by_key=by_key)

    def run(self, request: HarnessRequest) -> HarnessResult:
        key = (request.task.id, request.condition)
        if key not in self.by_key:
            raise KeyError(
                f"Replay row missing for task={request.task.id} condition={request.condition.value}"
            )
        return self.by_key[key]


class DSPyRouter:
    """Optional DSPy router adapter.

    This wrapper is intentionally narrow. It is used only for skill selection
    metadata experiments and can be swapped into a custom harness.
    """

    def __init__(self, model_name: str):
        import dspy

        self._dspy = dspy
        self._lm = dspy.LM(model=model_name, temperature=0.0)
        self._selector = dspy.Predict(
            "task_prompt, skill_options -> selected_skill, rationale",
            instructions=(
                "Select the best skill for this task. "
                "Return NONE when no listed skill should be used."
            ),
        )

    def route(self, task_prompt: str, skills: list[SkillArtifact]) -> str | None:
        if not skills:
            return None

        skill_options = "\n".join(
            [f"- {skill.name}: {skill.description}" for skill in skills] + ["- NONE: no skill"]
        )

        with self._dspy.context(lm=self._lm):
            prediction = self._selector(task_prompt=task_prompt, skill_options=skill_options)

        selected = str(getattr(prediction, "selected_skill", "")).strip()
        if not selected or selected.upper() == "NONE":
            return None
        return selected
