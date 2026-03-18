from pathlib import Path

from skills_evaluator.evaluator import SkillEvaluator
from skills_evaluator.harness import HeuristicHarness
from skills_evaluator.reporting import render_markdown_report
from skills_evaluator.skill_artifact import load_skill_artifact
from skills_evaluator.task_dataset import load_task_dataset


def test_render_markdown_report_contains_core_sections() -> None:
    skill = load_skill_artifact(Path("examples/skills/sample-code-review"))
    dataset = load_task_dataset(Path("examples/tasks.yaml"))
    evaluator = SkillEvaluator(harness=HeuristicHarness(seed=4))

    result = evaluator.evaluate(skill=skill, dataset=dataset)
    report = render_markdown_report(result=result, skill=skill, dataset=dataset)

    assert "# Skill Evaluation Report" in report
    assert "## Condition Results" in report
    assert "## Derived Effects" in report
    assert "## Recommendation" in report
