from __future__ import annotations

import re
from datetime import UTC, datetime

from skills_evaluator.models import LintIssue, LintSeverity, SkillArtifact

_NAME_PATTERN = re.compile(r"^[a-z0-9-]+$")
_DATE_PATTERN = re.compile(r"\b(20\d{2}|19\d{2})\b")
_HEADING_PATTERN = re.compile(r"^#+\s", re.MULTILINE)
_REFERENCE_PATTERN = re.compile(r"(?:see|read)\s+([\w./-]+\.md)", re.IGNORECASE)


_GENERIC_PHRASES = [
    "as an ai",
    "this article",
    "in this article",
    "the following is an overview",
    "generally speaking",
]


def lint_skill_artifact(skill: SkillArtifact, max_lines: int = 500) -> list[LintIssue]:
    issues: list[LintIssue] = []

    if len(skill.name) > 64:
        issues.append(
            LintIssue(
                code="NAME_TOO_LONG",
                severity=LintSeverity.ERROR,
                message="Skill name exceeds 64 characters.",
                hint="Use a concise, hyphenated action-oriented name.",
            )
        )

    if not _NAME_PATTERN.match(skill.name):
        issues.append(
            LintIssue(
                code="NAME_FORMAT",
                severity=LintSeverity.ERROR,
                message="Skill name must use lowercase letters, numbers, and hyphens only.",
                hint="Example: optimizing-build-cache",
            )
        )

    if len(skill.description) > 1024:
        issues.append(
            LintIssue(
                code="DESCRIPTION_TOO_LONG",
                severity=LintSeverity.ERROR,
                message="Description exceeds 1024 characters.",
                hint="Keep only the capability + trigger conditions.",
            )
        )

    lowered = skill.description.lower()
    if " i " in f" {lowered} " or lowered.startswith("i "):
        issues.append(
            LintIssue(
                code="DESCRIPTION_POV",
                severity=LintSeverity.WARNING,
                message="Description appears first-person; third-person works better for routing.",
                hint="Use wording like 'Analyzes X. Use when Y.'",
            )
        )

    if skill.line_count > max_lines:
        issues.append(
            LintIssue(
                code="SKILL_TOO_LONG",
                severity=LintSeverity.WARNING,
                message=f"SKILL.md body is {skill.line_count} lines; target <= {max_lines}.",
                hint=(
                    "Move deep reference material into support files and keep SKILL.md as an index."
                ),
            )
        )

    heading_count = len(_HEADING_PATTERN.findall(skill.skill_md))
    if heading_count < 2 and skill.line_count > 120:
        issues.append(
            LintIssue(
                code="LOW_STRUCTURE",
                severity=LintSeverity.WARNING,
                message="Long skill body has few headings; structure may be hard to navigate.",
                hint="Add clear sections for scope, workflow, and anti-cases.",
            )
        )

    if skill.support_files:
        references = set(_REFERENCE_PATTERN.findall(skill.skill_md))
        if not references:
            issues.append(
                LintIssue(
                    code="UNREFERENCED_SUPPORT",
                    severity=LintSeverity.WARNING,
                    message="Support files exist but SKILL.md does not explicitly reference them.",
                    hint="Add one-level references from SKILL.md to support files.",
                )
            )

    body_lowered = skill.skill_md.lower()
    for phrase in _GENERIC_PHRASES:
        if phrase in body_lowered:
            issues.append(
                LintIssue(
                    code="GENERIC_TEXT",
                    severity=LintSeverity.WARNING,
                    message=f"Potentially generic content detected: '{phrase}'.",
                    hint="Prefer repository-specific procedures over broad background text.",
                )
            )
            break

    years = {int(match.group(1)) for match in _DATE_PATTERN.finditer(skill.skill_md)}
    current_year = datetime.now(UTC).year
    if years and min(years) <= current_year - 2:
        issues.append(
            LintIssue(
                code="TIME_SENSITIVE",
                severity=LintSeverity.INFO,
                message="Skill contains explicit years; verify guidance is not stale.",
                hint="Prefer durable procedures over date-sensitive statements.",
            )
        )

    for rel_path, content in skill.support_files.items():
        lines = content.splitlines()
        if len(lines) > 100 and "contents" not in content.lower()[:300]:
            issues.append(
                LintIssue(
                    code="LONG_SUPPORT_NO_TOC",
                    severity=LintSeverity.INFO,
                    message=(
                        f"Support file '{rel_path}' exceeds 100 lines "
                        "without an obvious table of contents."
                    ),
                    hint="Add a short contents section at the top.",
                )
            )

    return issues
