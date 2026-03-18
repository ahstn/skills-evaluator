from __future__ import annotations

from collections import defaultdict
from statistics import mean

from skills_evaluator.models import (
    ConditionName,
    ConditionSummary,
    DerivedEffects,
    EvaluateConfig,
    SkillVerdict,
    TaskRunRow,
    VerdictThresholds,
)


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def precision_recall_fbeta(
    tp: int, fp: int, fn: int, beta: float = 0.5
) -> tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    beta_sq = beta * beta
    denom = (beta_sq * precision) + recall
    fbeta = _safe_div((1 + beta_sq) * precision * recall, denom)
    return precision, recall, fbeta


def summarize_condition(rows: list[TaskRunRow], condition: ConditionName) -> ConditionSummary:
    scoped = [row for row in rows if row.condition == condition]
    total = len(scoped)
    pass_rate = _safe_div(sum(1 for row in scoped if row.passed), total)
    avg_cost = mean([row.cost_usd for row in scoped]) if scoped else 0.0
    avg_latency = mean([row.latency_s for row in scoped]) if scoped else 0.0
    avg_prompt_tokens = mean([row.prompt_tokens for row in scoped]) if scoped else 0.0
    avg_completion_tokens = mean([row.completion_tokens for row in scoped]) if scoped else 0.0
    avg_unnecessary_tool_calls = (
        mean([row.unnecessary_tool_calls for row in scoped]) if scoped else 0.0
    )

    tp = sum(1 for row in scoped if row.should_activate and row.activation_actual)
    fp = sum(1 for row in scoped if (not row.should_activate) and row.activation_actual)
    tn = sum(1 for row in scoped if (not row.should_activate) and (not row.activation_actual))
    fn = sum(1 for row in scoped if row.should_activate and (not row.activation_actual))

    precision, recall, f05 = precision_recall_fbeta(tp=tp, fp=fp, fn=fn, beta=0.5)

    return ConditionSummary(
        condition=condition,
        total=total,
        pass_rate=pass_rate,
        avg_cost_usd=avg_cost,
        avg_latency_s=avg_latency,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
        activation_precision=precision,
        activation_recall=recall,
        activation_f05=f05,
        false_positive_rate=_safe_div(fp, fp + tn),
        false_negative_rate=_safe_div(fn, fn + tp),
        avg_unnecessary_tool_calls=avg_unnecessary_tool_calls,
    )


def aggregate_conditions(
    rows: list[TaskRunRow], conditions: list[ConditionName]
) -> dict[ConditionName, ConditionSummary]:
    return {condition: summarize_condition(rows, condition) for condition in conditions}


def _pass_rate(
    rows: list[TaskRunRow], condition: ConditionName, only_negatives: bool = False
) -> float:
    scoped = [row for row in rows if row.condition == condition]
    if only_negatives:
        scoped = [row for row in scoped if not row.should_activate]
    return _safe_div(sum(1 for row in scoped if row.passed), len(scoped))


def _avg(rows: list[TaskRunRow], condition: ConditionName, field: str) -> float:
    scoped = [row for row in rows if row.condition == condition]
    if not scoped:
        return 0.0
    return mean([getattr(row, field) for row in scoped])


def compute_derived_effects(rows: list[TaskRunRow]) -> DerivedEffects:
    baseline_pass = _pass_rate(rows, ConditionName.BASELINE)
    auto_pass = _pass_rate(rows, ConditionName.AUTO_REAL)
    oracle_real_pass = _pass_rate(rows, ConditionName.ORACLE_REAL)
    oracle_sham_pass = _pass_rate(rows, ConditionName.ORACLE_SHAM)
    baseline_neg = _pass_rate(rows, ConditionName.BASELINE, only_negatives=True)
    forced_negative_pass = _pass_rate(rows, ConditionName.FORCED_NEGATIVE, only_negatives=True)

    baseline_cost = _avg(rows, ConditionName.BASELINE, "cost_usd")
    auto_cost = _avg(rows, ConditionName.AUTO_REAL, "cost_usd")
    baseline_latency = _avg(rows, ConditionName.BASELINE, "latency_s")
    auto_latency = _avg(rows, ConditionName.AUTO_REAL, "latency_s")
    baseline_prompt = _avg(rows, ConditionName.BASELINE, "prompt_tokens")
    auto_prompt = _avg(rows, ConditionName.AUTO_REAL, "prompt_tokens")

    return DerivedEffects(
        net_gain=auto_pass - baseline_pass,
        selection_gap=oracle_real_pass - auto_pass,
        content_gain=oracle_real_pass - oracle_sham_pass,
        misfire_harm=baseline_neg - forced_negative_pass,
        cost_delta=_safe_div(auto_cost, baseline_cost) - 1 if baseline_cost > 0 else 0.0,
        latency_delta=_safe_div(auto_latency, baseline_latency) - 1
        if baseline_latency > 0
        else 0.0,
        extra_prompt_tokens=auto_prompt - baseline_prompt,
    )


def _activation_quality(
    conditions: dict[ConditionName, ConditionSummary],
) -> tuple[float, float, float]:
    # Prefer T0 for end-to-end routing signal; fall back to S0.
    summary = conditions.get(ConditionName.AUTO_REAL) or conditions.get(ConditionName.SELECTOR)
    if summary is None:
        return 0.0, 0.0, 0.0
    return (
        summary.activation_precision or 0.0,
        summary.activation_recall or 0.0,
        summary.activation_f05 or 0.0,
    )


def classify_verdict(
    conditions: dict[ConditionName, ConditionSummary],
    derived: DerivedEffects,
    thresholds: VerdictThresholds,
) -> tuple[SkillVerdict, list[str]]:
    reasons: list[str] = []
    precision, recall, f05 = _activation_quality(conditions)

    if (
        derived.net_gain <= thresholds.harmful_net_drop_pp
        or (derived.content_gain <= 0 and derived.cost_delta > 0)
        or derived.misfire_harm > thresholds.harmful_misfire_pp
    ):
        if derived.net_gain <= thresholds.harmful_net_drop_pp:
            reasons.append("End-to-end pass rate is materially worse than baseline.")
        if derived.content_gain <= 0:
            reasons.append(
                "Oracle real does not outperform sham; content likely not adding unique value."
            )
        if derived.misfire_harm > thresholds.harmful_misfire_pp:
            reasons.append("False-trigger harm on negatives is too high.")
        return SkillVerdict.HARMFUL, reasons

    helpful = (
        derived.net_gain >= thresholds.helpful_net_gain_pp
        and derived.content_gain > 0
        and precision >= thresholds.min_precision
        and derived.misfire_harm <= thresholds.harmful_misfire_pp
        and (derived.cost_delta <= thresholds.warning_cost_delta or derived.net_gain >= 0.06)
    )

    if helpful:
        reasons.append("Auto-real pass rate is materially above baseline.")
        reasons.append("Oracle real outperforms sham, indicating meaningful skill content.")
        if derived.selection_gap > thresholds.noise_band_pp:
            reasons.append("Routing still leaves measurable headroom versus oracle activation.")
            return SkillVerdict.HELPFUL_ROUTING_LIMITED, reasons
        return SkillVerdict.HELPFUL, reasons

    if abs(derived.net_gain) <= thresholds.noise_band_pp:
        reasons.append("Net gain is inside noise band.")
    if derived.content_gain <= thresholds.noise_band_pp:
        reasons.append("Sham-adjusted content gain is weak.")
    if precision < thresholds.min_precision:
        reasons.append("Activation precision is below target.")
    if recall < thresholds.min_recall:
        reasons.append("Activation recall is below target.")

    return SkillVerdict.NEUTRAL, reasons


def model_selection_utility(
    conditions: dict[ConditionName, ConditionSummary],
    derived: DerivedEffects,
) -> float:
    auto = conditions.get(ConditionName.AUTO_REAL)
    selector = conditions.get(ConditionName.SELECTOR)

    quality = auto.pass_rate if auto else 0.0
    content_gain = derived.content_gain
    precision = auto.activation_precision if auto and auto.activation_precision is not None else 0.0
    if precision == 0.0 and selector and selector.activation_precision is not None:
        precision = selector.activation_precision

    efficiency_penalty = (
        max(0.0, derived.cost_delta) * 0.25 + max(0.0, derived.latency_delta) * 0.15
    )
    token_penalty = max(0.0, derived.extra_prompt_tokens) / 2500.0

    return quality + (0.30 * content_gain) + (0.10 * precision) - efficiency_penalty - token_penalty


def failure_bucket_counts(rows: list[TaskRunRow]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        key = row.failure_bucket or "none"
        counts[key] += 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def aggregate_all(
    rows: list[TaskRunRow], config: EvaluateConfig
) -> tuple[dict[ConditionName, ConditionSummary], DerivedEffects, SkillVerdict, list[str]]:
    conditions = aggregate_conditions(rows, config.conditions)
    derived = compute_derived_effects(rows)
    verdict, reasons = classify_verdict(
        conditions=conditions, derived=derived, thresholds=config.thresholds
    )
    return conditions, derived, verdict, reasons
