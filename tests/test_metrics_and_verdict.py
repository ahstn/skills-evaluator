from skills_evaluator.metrics import classify_verdict, precision_recall_fbeta
from skills_evaluator.models import (
    ConditionName,
    ConditionSummary,
    DerivedEffects,
    SkillVerdict,
    VerdictThresholds,
)


def _summary(
    condition: ConditionName, pass_rate: float, precision: float = 0.8, recall: float = 0.7
) -> ConditionSummary:
    return ConditionSummary(
        condition=condition,
        total=10,
        pass_rate=pass_rate,
        avg_cost_usd=0.01,
        avg_latency_s=1.2,
        avg_prompt_tokens=400,
        avg_completion_tokens=120,
        activation_precision=precision,
        activation_recall=recall,
        activation_f05=precision,
        false_positive_rate=0.1,
        false_negative_rate=0.2,
    )


def test_precision_recall_fbeta() -> None:
    p, r, f = precision_recall_fbeta(tp=8, fp=2, fn=4, beta=0.5)
    assert round(p, 3) == 0.8
    assert round(r, 3) == 0.667
    assert 0.7 < f < 0.78


def test_classify_helpful() -> None:
    conditions = {
        ConditionName.AUTO_REAL: _summary(
            ConditionName.AUTO_REAL, pass_rate=0.78, precision=0.82, recall=0.68
        ),
        ConditionName.SELECTOR: _summary(
            ConditionName.SELECTOR, pass_rate=0.75, precision=0.82, recall=0.68
        ),
    }
    derived = DerivedEffects(
        net_gain=0.08,
        selection_gap=0.01,
        content_gain=0.05,
        misfire_harm=0.01,
        cost_delta=0.08,
        latency_delta=0.09,
        extra_prompt_tokens=150,
    )

    verdict, _ = classify_verdict(conditions, derived, VerdictThresholds())
    assert verdict == SkillVerdict.HELPFUL


def test_classify_harmful() -> None:
    conditions = {
        ConditionName.AUTO_REAL: _summary(
            ConditionName.AUTO_REAL, pass_rate=0.40, precision=0.5, recall=0.3
        ),
    }
    derived = DerivedEffects(
        net_gain=-0.08,
        selection_gap=0.0,
        content_gain=-0.01,
        misfire_harm=0.07,
        cost_delta=0.30,
        latency_delta=0.25,
        extra_prompt_tokens=800,
    )

    verdict, reasons = classify_verdict(conditions, derived, VerdictThresholds())
    assert verdict == SkillVerdict.HARMFUL
    assert reasons
