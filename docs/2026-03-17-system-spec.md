# Skills Evaluator and Optimizer System Spec

Date: 2026-03-17

This spec codifies the implemented system in `src/skills_evaluator`.

## 1) Minimal artifact schema

Implemented as `SkillArtifact` in `src/skills_evaluator/models.py`.

Fields:
- `name`
- `description`
- `skill_md`
- `support_files`
- `source_dir`
- `metadata`

Design constraints enforced:
- concise metadata for routing quality
- skill body can be large but should remain focused
- support files are optional and loaded by reference

## 2) Task dataset design

Implemented as `TaskExample` + `TaskDataset` in `src/skills_evaluator/models.py`, loader in `src/skills_evaluator/task_dataset.py`.

Per-task required fields:
- `id`
- `prompt`
- `split` (`train`, `validation`, `test`)
- `family`
- `should_activate`

Optional fields:
- `expected_output`
- `tags`
- `metadata` (e.g., synthetic baseline difficulty)

## 3) Evaluation harness spec

Harness interface: `AgentHarness` protocol in `src/skills_evaluator/harness.py`.

Request:
- task
- condition
- candidate skill
- placebo skill
- distractor skills

Result:
- pass/fail
- activation behavior
- selected skills
- cost/latency/token usage
- trace summary and failure bucket

Included harnesses:
- `HeuristicHarness` for cheap practical loops
- `ReplayHarness` for reproducible expensive-run replay
- `DSPyRouter` helper for metadata routing experiments

## 4) Meaning test protocol

Implemented by evaluator matrix in `src/skills_evaluator/evaluator.py` and metrics in `src/skills_evaluator/metrics.py`.

Conditions:
- `baseline` (B0)
- `selector` (S0)
- `oracle_real` (E0)
- `oracle_sham` (E1)
- `forced_negative` (E2)
- `auto_real` (T0)

Derived effects:
- `net_gain = pass(T0) - pass(B0)`
- `selection_gap = pass(E0) - pass(T0)`
- `content_gain = pass(E0) - pass(E1)`
- `misfire_harm = pass(B0|neg) - pass(E2|neg)`
- plus cost/latency deltas and token drag

## 5) GEPA optimizer loop spec

Implemented in `src/skills_evaluator/optimize.py`.

Phases:
1. metadata optimization (`description`, `name`)
2. body optimization (`skill_md`, optional description tightening)

Backends:
- local mutation backend (default)
- optional GEPA backend using `optimize_anything`

Practical loop constraints:
- early stop when skill has no positive signal
- optimize on train+validation subset
- cap artifact growth ratio
- preserve evaluation matrix framing

## 6) Reporting template

Implemented in `src/skills_evaluator/reporting.py`.

Report sections:
- identity
- dataset
- condition results table
- derived effects
- failure modes
- recommendation/verdict

Output is markdown and designed for quick keep/revise/delete decisions.

## 7) Go/no-go rule

Implemented by verdict classification in `classify_verdict` (`src/skills_evaluator/metrics.py`).

Verdicts:
- `helpful`
- `helpful_routing_limited`
- `neutral`
- `harmful`

Key decision logic:
- requires sham-adjusted improvement for positive verdicts
- penalizes false-trigger harm and poor precision
- treats small deltas as noise bands
- cost/latency regressions can block promotion unless quality gains are material
