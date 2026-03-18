from skills_evaluator.linting import lint_skill_artifact
from skills_evaluator.models import SkillArtifact


def test_lint_flags_generic_phrase() -> None:
    skill = SkillArtifact(
        name="valid-name",
        description="Analyzes pull requests. Use when reviewing Python diffs.",
        skill_md="# Intro\nAs an AI, this article explains everything in detail.\n",
    )

    issues = lint_skill_artifact(skill)
    codes = {issue.code for issue in issues}
    assert "GENERIC_TEXT" in codes


def test_lint_flags_name_and_size_constraints() -> None:
    big_body = "\n".join(["line"] * 520)
    skill = SkillArtifact(
        name="Invalid_Name",
        description="A" * 20,
        skill_md=big_body,
    )

    issues = lint_skill_artifact(skill)
    codes = {issue.code for issue in issues}
    assert "NAME_FORMAT" in codes
    assert "SKILL_TOO_LONG" in codes
