from pathlib import Path

from skills_evaluator.evaluator import SkillEvaluator
from skills_evaluator.harness import HeuristicHarness
from skills_evaluator.models import ConditionName, SplitName
from skills_evaluator.skill_artifact import load_skill_artifact
from skills_evaluator.task_dataset import load_task_dataset


def test_evaluator_runs_all_conditions() -> None:
    skill = load_skill_artifact(Path("examples/skills/sample-code-review"))
    dataset = load_task_dataset(Path("examples/tasks.yaml"))
    evaluator = SkillEvaluator(harness=HeuristicHarness(seed=7))

    result = evaluator.evaluate(skill=skill, dataset=dataset)

    assert result.rows
    condition_set = {row.condition for row in result.rows}
    assert {
        ConditionName.BASELINE,
        ConditionName.SELECTOR,
        ConditionName.ORACLE_REAL,
        ConditionName.ORACLE_SHAM,
        ConditionName.FORCED_NEGATIVE,
        ConditionName.AUTO_REAL,
    }.issubset(condition_set)

    assert result.skill_name == skill.name
    assert result.verdict is not None


def test_train_val_subset_behavior() -> None:
    skill = load_skill_artifact(Path("examples/skills/sample-code-review"))
    dataset = load_task_dataset(Path("examples/tasks.yaml"))
    evaluator = SkillEvaluator(harness=HeuristicHarness(seed=3))

    result = evaluator.evaluate(skill=skill, dataset=dataset)
    test_rows = [
        row
        for row in result.rows
        if row.split == SplitName.TEST and row.condition == ConditionName.AUTO_REAL
    ]
    assert len(test_rows) == 6
