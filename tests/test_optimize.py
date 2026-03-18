from pathlib import Path

from skills_evaluator.evaluator import SkillEvaluator
from skills_evaluator.harness import HeuristicHarness
from skills_evaluator.optimize import SkillOptimizer
from skills_evaluator.skill_artifact import load_skill_artifact
from skills_evaluator.task_dataset import load_task_dataset


def test_optimizer_runs_local_loop() -> None:
    skill = load_skill_artifact(Path("examples/skills/sample-code-review"))
    dataset = load_task_dataset(Path("examples/tasks.yaml"))

    evaluator = SkillEvaluator(harness=HeuristicHarness(seed=9))
    optimizer = SkillOptimizer(evaluator=evaluator, backend="local")

    result = optimizer.optimize(skill=skill, dataset=dataset)

    assert result.best_skill.name
    assert result.candidates
    assert result.best.verdict is not None
