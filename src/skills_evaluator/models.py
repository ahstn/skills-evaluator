from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SplitName(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class ConditionName(StrEnum):
    BASELINE = "baseline"  # B0
    SELECTOR = "selector"  # S0
    ORACLE_REAL = "oracle_real"  # E0
    ORACLE_SHAM = "oracle_sham"  # E1
    FORCED_NEGATIVE = "forced_negative"  # E2
    AUTO_REAL = "auto_real"  # T0


class ActivationErrorType(StrEnum):
    TP = "tp"
    TN = "tn"
    FP = "fp"
    FN = "fn"


class SkillVerdict(StrEnum):
    HELPFUL = "helpful"
    HELPFUL_ROUTING_LIMITED = "helpful_routing_limited"
    NEUTRAL = "neutral"
    HARMFUL = "harmful"


class SkillArtifact(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    skill_md: str = ""
    support_files: dict[str, str] = Field(default_factory=dict)
    source_dir: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def line_count(self) -> int:
        return len(self.skill_md.splitlines())

    @property
    def token_estimate(self) -> int:
        # Lightweight approximation for ranking/guardrails.
        return max(1, len(self.skill_md) // 4)


class TaskExample(BaseModel):
    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    split: SplitName
    family: str = Field(default="default", min_length=1)
    should_activate: bool
    expected_output: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskDataset(BaseModel):
    tasks: list[TaskExample] = Field(min_length=1)

    @model_validator(mode="after")
    def ensure_unique_ids(self) -> TaskDataset:
        ids = [task.id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Task IDs must be unique")
        return self

    def by_split(self, split: SplitName) -> list[TaskExample]:
        return [task for task in self.tasks if task.split == split]


class HarnessRequest(BaseModel):
    task: TaskExample
    condition: ConditionName
    candidate_skill: SkillArtifact | None = None
    placebo_skill: SkillArtifact | None = None
    distractor_skills: list[SkillArtifact] = Field(default_factory=list)
    seed: int = 0


class HarnessResult(BaseModel):
    passed: bool
    selected_skill_names: list[str] = Field(default_factory=list)
    activation_actual: bool = False
    output_summary: str = ""
    verifier_output: str = ""
    trace_summary: str = ""
    feedback_text: str = ""
    failure_bucket: str | None = None
    tool_failures: list[str] = Field(default_factory=list)
    files_read: list[str] = Field(default_factory=list)
    skill_sections_read: list[str] = Field(default_factory=list)
    support_files_read: list[str] = Field(default_factory=list)
    unnecessary_tool_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    semantic_drift_flag: bool = False


class TaskRunRow(BaseModel):
    task_id: str
    split: SplitName
    family: str
    condition: ConditionName
    passed: bool
    should_activate: bool
    activation_actual: bool
    activation_error_type: ActivationErrorType
    selected_skill_names: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    unnecessary_tool_calls: int = 0
    failure_bucket: str | None = None
    trace_summary: str = ""
    feedback_text: str = ""
    output_summary: str = ""
    skill_sections_read: list[str] = Field(default_factory=list)
    support_files_read: list[str] = Field(default_factory=list)
    files_read: list[str] = Field(default_factory=list)
    semantic_drift_flag: bool = False


class ConditionSummary(BaseModel):
    condition: ConditionName
    total: int
    pass_rate: float
    avg_cost_usd: float
    avg_latency_s: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    activation_precision: float | None = None
    activation_recall: float | None = None
    activation_f05: float | None = None
    false_positive_rate: float | None = None
    false_negative_rate: float | None = None
    avg_unnecessary_tool_calls: float = 0.0


class DerivedEffects(BaseModel):
    net_gain: float = 0.0
    selection_gap: float = 0.0
    content_gain: float = 0.0
    misfire_harm: float = 0.0
    cost_delta: float = 0.0
    latency_delta: float = 0.0
    extra_prompt_tokens: float = 0.0


class VerdictThresholds(BaseModel):
    noise_band_pp: float = 0.02
    helpful_net_gain_pp: float = 0.03
    helpful_content_gain_pp: float = 0.02
    harmful_net_drop_pp: float = -0.02
    harmful_misfire_pp: float = 0.05
    warning_cost_delta: float = 0.25
    warning_latency_delta: float = 0.20
    min_precision: float = 0.65
    min_recall: float = 0.40


class EvaluationResult(BaseModel):
    skill_name: str
    conditions: dict[ConditionName, ConditionSummary]
    derived: DerivedEffects
    verdict: SkillVerdict
    verdict_reasons: list[str] = Field(default_factory=list)
    rows: list[TaskRunRow]
    lint_issues: list[dict[str, Any]] = Field(default_factory=list)


class OptimizationConfig(BaseModel):
    metadata_candidates: int = 12
    body_candidates: int = 10
    structure_candidates: int = 4
    top_k: int = 3
    minibatch_size: int = 3
    selection_f05_target: float = 0.75
    max_skill_growth_ratio: float = 1.25


class CandidateRecord(BaseModel):
    candidate_id: str
    phase: str
    parent_id: str | None = None
    summary_score: float = 0.0
    skill: SkillArtifact
    metrics: dict[str, float] = Field(default_factory=dict)


class OptimizationResult(BaseModel):
    baseline: EvaluationResult
    best: EvaluationResult
    best_skill: SkillArtifact
    candidates: list[CandidateRecord] = Field(default_factory=list)


def classify_activation_error(
    should_activate: bool,
    activation_actual: bool,
) -> ActivationErrorType:
    if should_activate and activation_actual:
        return ActivationErrorType.TP
    if not should_activate and not activation_actual:
        return ActivationErrorType.TN
    if not should_activate and activation_actual:
        return ActivationErrorType.FP
    return ActivationErrorType.FN


class LintSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class LintIssue(BaseModel):
    code: str
    severity: LintSeverity
    message: str
    hint: str | None = None


class EvaluateConfig(BaseModel):
    conditions: list[ConditionName] = Field(
        default_factory=lambda: [
            ConditionName.BASELINE,
            ConditionName.SELECTOR,
            ConditionName.ORACLE_REAL,
            ConditionName.ORACLE_SHAM,
            ConditionName.FORCED_NEGATIVE,
            ConditionName.AUTO_REAL,
        ]
    )
    include_splits: list[SplitName] = Field(
        default_factory=lambda: [SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST]
    )
    thresholds: VerdictThresholds = Field(default_factory=VerdictThresholds)

    @field_validator("conditions")
    @classmethod
    def ensure_unique_conditions(cls, value: list[ConditionName]) -> list[ConditionName]:
        if len(value) != len(set(value)):
            raise ValueError("conditions must be unique")
        return value
