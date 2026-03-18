from skills_evaluator.models import SkillArtifact  # noqa: I001


_GENERIC_LINES = [
    "Use standard problem-solving steps and rely on baseline model reasoning.",
    "Keep outputs clear, concise, and aligned with project conventions.",
    "Validate results before finalizing and avoid unnecessary complexity.",
    "When uncertain, gather context first and proceed incrementally.",
    "Prefer maintainable approaches and communicate assumptions explicitly.",
]


def build_placebo_skill(skill: SkillArtifact) -> SkillArtifact:
    """Create a same-shape, low-information placebo skill.

    The placebo keeps similar section structure and approximate length to isolate
    the impact of meaningful procedural content from token-load effects.
    """

    source_lines = skill.skill_md.splitlines()
    output_lines: list[str] = []
    generic_idx = 0

    for line in source_lines:
        if line.strip().startswith("#"):
            output_lines.append(line)
            continue

        if not line.strip():
            output_lines.append("")
            continue

        output_lines.append(_GENERIC_LINES[generic_idx % len(_GENERIC_LINES)])
        generic_idx += 1

    if not output_lines:
        output_lines = [
            "# Overview",
            _GENERIC_LINES[0],
            "",
            "# Workflow",
            _GENERIC_LINES[1],
            _GENERIC_LINES[2],
        ]

    return SkillArtifact(
        name=f"{skill.name}-placebo",
        description="Provides generic procedural guidance with similar structure and token load.",
        skill_md="\n".join(output_lines).strip() + "\n",
        support_files={},
        metadata={"source": "placebo", "paired_skill": skill.name},
    )
