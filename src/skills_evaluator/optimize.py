from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass

from skills_evaluator.evaluator import SkillEvaluator
from skills_evaluator.metrics import model_selection_utility
from skills_evaluator.models import (
    CandidateRecord,
    ConditionName,
    EvaluateConfig,
    OptimizationConfig,
    OptimizationResult,
    SkillArtifact,
    SplitName,
    TaskDataset,
)


@dataclass
class LocalMutationBackend:
    seed: int = 0

    def generate(self, skill: SkillArtifact, phase: str, n: int) -> list[SkillArtifact]:
        mutations: list[SkillArtifact] = []
        strategies = [
            self._tighten_description,
            self._add_negative_trigger,
            self._compress_intro,
            self._focus_workflow,
        ]

        for idx in range(n):
            strategy = strategies[idx % len(strategies)]
            mutations.append(strategy(skill, idx))

        return mutations

    def _tighten_description(self, skill: SkillArtifact, idx: int) -> SkillArtifact:
        desc = skill.description.strip().rstrip(".")
        if "Use when" not in desc:
            desc = (
                f"{desc}. "
                "Use when the task explicitly matches this workflow "
                "and avoid unrelated tasks."
            )
        else:
            desc = desc.replace("Use when", "Use only when")
        return skill.model_copy(update={"description": desc})

    def _add_negative_trigger(self, skill: SkillArtifact, idx: int) -> SkillArtifact:
        section = "\n## When Not To Use\n- Do not use this skill for loosely related requests.\n"
        if "## When Not To Use" in skill.skill_md:
            body = skill.skill_md
        else:
            body = skill.skill_md.rstrip() + "\n" + section
        return skill.model_copy(update={"skill_md": body})

    def _compress_intro(self, skill: SkillArtifact, idx: int) -> SkillArtifact:
        lines = skill.skill_md.splitlines()
        compressed: list[str] = []
        intro_budget = 18
        in_intro = True
        for line in lines:
            if in_intro and line.strip().startswith("##"):
                in_intro = False
            if in_intro and line.strip() and not line.strip().startswith("#"):
                if intro_budget <= 0:
                    continue
                intro_budget -= 1
            compressed.append(line)
        body = "\n".join(compressed).strip() + "\n"
        return skill.model_copy(update={"skill_md": body})

    def _focus_workflow(self, skill: SkillArtifact, idx: int) -> SkillArtifact:
        if "## Workflow" in skill.skill_md:
            body = skill.skill_md
        else:
            workflow = textwrap.dedent(
                """
                ## Workflow
                1. Confirm this skill is in-scope before execution.
                2. Execute the minimal procedure needed to satisfy the task.
                3. Validate outputs with a deterministic check when possible.
                4. Stop once verification passes.
                """
            ).strip()
            body = skill.skill_md.rstrip() + "\n\n" + workflow + "\n"
        return skill.model_copy(update={"skill_md": body})


class GepaMutationBackend:
    def __init__(self, reflection_model: str, max_metric_calls: int = 30):
        self.reflection_model = reflection_model
        self.max_metric_calls = max_metric_calls

    def optimize(
        self,
        seed_skill: SkillArtifact,
        evaluator: Callable[[SkillArtifact], tuple[float, dict]],
        fields: list[str],
        objective: str,
    ) -> SkillArtifact:
        import gepa.optimize_anything as oa

        seed_candidate = {
            "name": seed_skill.name,
            "description": seed_skill.description,
            "skill_md": seed_skill.skill_md,
        }

        def _eval(candidate: dict[str, str]) -> tuple[float, dict]:
            updated = seed_skill.model_copy(
                update={
                    "name": candidate.get("name", seed_skill.name),
                    "description": candidate.get("description", seed_skill.description),
                    "skill_md": candidate.get("skill_md", seed_skill.skill_md),
                }
            )
            score, side_info = evaluator(updated)
            return score, side_info

        config = oa.GEPAConfig(
            engine=oa.EngineConfig(max_metric_calls=self.max_metric_calls),
            reflection=oa.ReflectionConfig(reflection_lm=self.reflection_model),
        )

        result = oa.optimize_anything(
            seed_candidate=seed_candidate,
            evaluator=_eval,
            objective=objective,
            config=config,
        )

        candidate = result.best_candidate
        if not isinstance(candidate, dict):
            raise TypeError("GEPA returned unexpected candidate format; expected dict[str, str]")

        updated_fields = {
            "name": candidate.get("name", seed_skill.name),
            "description": candidate.get("description", seed_skill.description),
            "skill_md": candidate.get("skill_md", seed_skill.skill_md),
        }

        for field in list(updated_fields):
            if field not in fields:
                updated_fields[field] = getattr(seed_skill, field)

        return seed_skill.model_copy(update=updated_fields)


class SkillOptimizer:
    def __init__(
        self,
        evaluator: SkillEvaluator,
        config: OptimizationConfig | None = None,
        backend: str = "local",
        gepa_reflection_model: str | None = None,
    ):
        self.evaluator = evaluator
        self.config = config or OptimizationConfig()
        self.local = LocalMutationBackend()
        self.backend = backend
        self.gepa_reflection_model = gepa_reflection_model

    def optimize(self, skill: SkillArtifact, dataset: TaskDataset) -> OptimizationResult:
        baseline = self._evaluate_full(skill, dataset)
        candidates: list[CandidateRecord] = [
            CandidateRecord(
                candidate_id="seed",
                phase="baseline",
                parent_id=None,
                summary_score=self._score(baseline),
                skill=skill,
                metrics={
                    "net_gain": baseline.derived.net_gain,
                    "content_gain": baseline.derived.content_gain,
                },
            )
        ]

        # Early stop for clearly non-promising skills.
        if baseline.derived.net_gain <= 0 and baseline.derived.content_gain <= 0:
            return OptimizationResult(
                baseline=baseline,
                best=baseline,
                best_skill=skill,
                candidates=candidates,
            )

        current_skill = skill
        best_eval = baseline

        current_skill, best_eval, phase_records = self._optimize_phase(
            phase="metadata",
            current_skill=current_skill,
            parent_id="seed",
            dataset=dataset,
            candidate_budget=self.config.metadata_candidates,
            fields=["description", "name"],
            objective=(
                "Improve skill routing precision and recall while keeping scope tight "
                "and avoiding false triggers."
            ),
            conditions=[ConditionName.BASELINE, ConditionName.SELECTOR, ConditionName.AUTO_REAL],
        )
        candidates.extend(phase_records)

        current_skill, best_eval, phase_records = self._optimize_phase(
            phase="body",
            current_skill=current_skill,
            parent_id=(phase_records[-1].candidate_id if phase_records else "seed"),
            dataset=dataset,
            candidate_budget=self.config.body_candidates,
            fields=["skill_md", "description"],
            objective=(
                "Improve execution quality beyond sham control while controlling token drag "
                "and latency."
            ),
            conditions=[
                ConditionName.BASELINE,
                ConditionName.ORACLE_REAL,
                ConditionName.ORACLE_SHAM,
                ConditionName.FORCED_NEGATIVE,
                ConditionName.AUTO_REAL,
            ],
        )
        candidates.extend(phase_records)

        final_eval = self._evaluate_full(current_skill, dataset)
        if self._score(final_eval) < self._score(best_eval):
            final_eval = best_eval

        return OptimizationResult(
            baseline=baseline,
            best=final_eval,
            best_skill=current_skill,
            candidates=candidates,
        )

    def _optimize_phase(
        self,
        phase: str,
        current_skill: SkillArtifact,
        parent_id: str,
        dataset: TaskDataset,
        candidate_budget: int,
        fields: list[str],
        objective: str,
        conditions: list[ConditionName],
    ) -> tuple[SkillArtifact, any, list[CandidateRecord]]:
        records: list[CandidateRecord] = []

        current_eval = self._evaluate_subset(current_skill, dataset, conditions)
        current_score = self._score(current_eval)

        if self.backend == "gepa" and self.gepa_reflection_model:
            try:
                current_skill = self._gepa_optimize(
                    seed_skill=current_skill,
                    dataset=dataset,
                    fields=fields,
                    objective=objective,
                    conditions=conditions,
                )
                current_eval = self._evaluate_subset(current_skill, dataset, conditions)
                current_score = self._score(current_eval)
                record = CandidateRecord(
                    candidate_id=f"{phase}-gepa",
                    phase=phase,
                    parent_id=parent_id,
                    summary_score=current_score,
                    skill=current_skill,
                    metrics={
                        "net_gain": current_eval.derived.net_gain,
                        "content_gain": current_eval.derived.content_gain,
                        "selection_gap": current_eval.derived.selection_gap,
                    },
                )
                records.append(record)
                return current_skill, current_eval, records
            except Exception:
                # Fall back to local search if GEPA is unavailable or misconfigured.
                pass

        variants = self.local.generate(current_skill, phase=phase, n=candidate_budget)
        best_skill = current_skill
        best_eval = current_eval
        best_score = current_score

        for idx, variant in enumerate(variants):
            eval_result = self._evaluate_subset(variant, dataset, conditions)
            score = self._score(eval_result)

            record = CandidateRecord(
                candidate_id=f"{phase}-{idx + 1}",
                phase=phase,
                parent_id=parent_id,
                summary_score=score,
                skill=variant,
                metrics={
                    "net_gain": eval_result.derived.net_gain,
                    "content_gain": eval_result.derived.content_gain,
                    "selection_gap": eval_result.derived.selection_gap,
                },
            )
            records.append(record)

            if score > best_score:
                growth_ratio = max(1.0, variant.line_count / max(1, current_skill.line_count))
                if growth_ratio <= self.config.max_skill_growth_ratio:
                    best_skill = variant
                    best_eval = eval_result
                    best_score = score

        return best_skill, best_eval, records

    def _evaluate_subset(
        self,
        skill: SkillArtifact,
        dataset: TaskDataset,
        conditions: list[ConditionName],
    ):
        config = EvaluateConfig(
            conditions=conditions,
            include_splits=[SplitName.TRAIN, SplitName.VALIDATION],
        )
        return self.evaluator.evaluate(skill=skill, dataset=dataset, config=config)

    def _evaluate_full(self, skill: SkillArtifact, dataset: TaskDataset):
        config = EvaluateConfig()
        return self.evaluator.evaluate(skill=skill, dataset=dataset, config=config)

    def _score(self, result) -> float:
        return model_selection_utility(result.conditions, result.derived)

    def _gepa_optimize(
        self,
        seed_skill: SkillArtifact,
        dataset: TaskDataset,
        fields: list[str],
        objective: str,
        conditions: list[ConditionName],
    ) -> SkillArtifact:
        if not self.gepa_reflection_model:
            raise RuntimeError("GEPA backend requires reflection model")

        backend = GepaMutationBackend(
            reflection_model=self.gepa_reflection_model,
            max_metric_calls=max(8, self.config.metadata_candidates + self.config.body_candidates),
        )

        def _eval(skill_variant: SkillArtifact) -> tuple[float, dict]:
            result = self._evaluate_subset(skill_variant, dataset, conditions)
            score = self._score(result)
            side_info = {
                "Feedback": "; ".join(result.verdict_reasons),
                "scores": {
                    "quality": result.conditions.get(ConditionName.AUTO_REAL).pass_rate
                    if result.conditions.get(ConditionName.AUTO_REAL)
                    else 0.0,
                    "selection": result.conditions.get(ConditionName.SELECTOR).activation_f05
                    if result.conditions.get(ConditionName.SELECTOR)
                    else 0.0,
                    "content_gain": result.derived.content_gain,
                    "cost": -result.derived.cost_delta,
                    "latency": -result.derived.latency_delta,
                },
            }
            return score, side_info

        return backend.optimize(
            seed_skill=seed_skill, evaluator=_eval, fields=fields, objective=objective
        )
