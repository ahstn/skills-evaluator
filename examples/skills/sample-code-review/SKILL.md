---
name: reviewing-python-prs
description: Reviews Python pull requests for bug risk, regression risk, and missing tests. Use when the task asks for review, risk assessment, or test gap analysis.
---

# Python PR Review

## Scope
Use this skill for code-review tasks where the goal is to identify correctness risks, behavior regressions, and missing tests.

## Workflow
1. Read changed files and map behavior changes.
2. Identify correctness bugs and edge-case regressions.
3. Check whether tests cover changed behavior.
4. Prioritize findings by user impact.
5. Summarize findings with concrete file and line references.

## Severity Rubric
- High: user-visible correctness breakage or data loss risk.
- Medium: likely regressions or incomplete validation.
- Low: maintainability issues without immediate behavior risk.

## References
- Test strategy: see `reference/testing-checks.md`
