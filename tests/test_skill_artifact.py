from pathlib import Path

from skills_evaluator.skill_artifact import load_skill_artifact, write_skill_artifact


def test_load_skill_artifact_reads_frontmatter_and_support_files() -> None:
    skill = load_skill_artifact(Path("examples/skills/sample-code-review"))

    assert skill.name == "reviewing-python-prs"
    assert "Reviews Python pull requests" in skill.description
    assert "## Workflow" in skill.skill_md
    assert "reference/testing-checks.md" in skill.support_files


def test_write_skill_artifact_roundtrip(tmp_path: Path) -> None:
    source = load_skill_artifact(Path("examples/skills/sample-code-review"))
    output_dir = tmp_path / "skill"
    write_skill_artifact(source, output_dir)

    reloaded = load_skill_artifact(output_dir)
    assert reloaded.name == source.name
    assert reloaded.description == source.description
    assert reloaded.skill_md == source.skill_md
    assert reloaded.support_files == source.support_files
