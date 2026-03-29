from __future__ import annotations

from pathlib import Path

import yaml

from skills_evaluator.models import SkillArtifact

_FRONTMATTER_DELIM = "---"


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith(_FRONTMATTER_DELIM):
        return {}, text

    lines = text.splitlines()
    if len(lines) < 3:
        return {}, text

    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == _FRONTMATTER_DELIM:
            end_idx = i
            break

    if end_idx is None:
        return {}, text

    raw_frontmatter = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    parsed = yaml.safe_load(raw_frontmatter) or {}
    if not isinstance(parsed, dict):
        raise ValueError("Invalid SKILL.md frontmatter; expected a YAML mapping")
    return parsed, body


def load_skill_artifact(skill_dir: Path) -> SkillArtifact:
    skill_dir = skill_dir.resolve()
    skill_path = skill_dir / "SKILL.md"
    if not skill_path.exists():
        raise FileNotFoundError(f"Missing skill file: {skill_path}")

    raw_skill = skill_path.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(raw_skill)

    name = frontmatter.get("name")
    description = frontmatter.get("description")
    if not name or not description:
        raise ValueError("SKILL.md frontmatter must include non-empty 'name' and 'description'")

    support_files: dict[str, str] = {}
    for path in sorted(skill_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "SKILL.md":
            continue
        if "evals" in path.relative_to(skill_dir).parts:
            continue
        rel = path.relative_to(skill_dir).as_posix()
        support_files[rel] = path.read_text(encoding="utf-8")

    return SkillArtifact(
        name=name,
        description=description,
        skill_md=body,
        support_files=support_files,
        source_dir=skill_dir,
    )


def render_skill_markdown(skill: SkillArtifact) -> str:
    frontmatter = {
        "name": skill.name,
        "description": skill.description,
    }
    yaml_blob = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    body = skill.skill_md.strip("\n") + "\n"
    return f"---\n{yaml_blob}\n---\n\n{body}"


def write_skill_artifact(skill: SkillArtifact, out_dir: Path) -> None:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    skill_path = out_dir / "SKILL.md"
    skill_path.write_text(render_skill_markdown(skill), encoding="utf-8")

    for rel_path, content in skill.support_files.items():
        path = out_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
