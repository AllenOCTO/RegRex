---
name: code-review
description: Review PRs, branches, commits, patches, and working-tree changes using repository evidence. Use for initial reviews, re-reviews after feedback, merge-readiness assessments, diff inspection, and verification that prior findings were addressed.
---

# Code Review

Review changes with repository and version-control access. Do not infer repository facts from the prompt diff alone.
Prioritize actionable, well-supported findings over speculative or repetitive commentary.

Use `git`, `gh`, and the repository filesystem directly when available. The investigative outcomes below are mandatory;
the named commands are examples, not a checklist. If a tool is unavailable, use an equivalent without skipping the
investigation.

Remain read-only unless the user separately asks for fixes or other mutations.

## Review scope

Default to `focused` review unless the user explicitly requests otherwise.

- `focused`: changed lines, direct dependencies, PR ancestry, CI, and targeted tests.
- `standard`: focused review plus affected integration paths.
- `comprehensive`: broad repository investigation or specialist/subagent review. Requires explicit user opt-in.

Do not launch specialist agents or perform repository-wide exploration in focused or standard mode unless a concrete unresolved finding requires it.

## Establish scope

1. Read applicable repository guidance, including `AGENTS.md` and instructions nearer the changed files.
2. Establish the real base, head, complete diff, and relevant history with `git`, typically using `git status`,
   `git merge-base`, `git diff`, and `git log`. Use the merge base so unrelated branch changes do not distort the diff.
3. For a GitHub PR, inspect its purpose, checks, prior reviews, and inline threads with `gh`, typically using
   `gh pr view`, `gh pr checks`, and `gh api`.
4. During a re-review, verify previous findings against the current head. Do not repeat resolved or outdated findings.

## Build repository evidence

Before making design or duplication claims:

- Search existing implementations, configuration, and tests with `rg` or `git grep`. Consult `git log -p`, `git blame`,
  or `gh search code` only when they add evidence.
- Inspect comparable modules to learn conventions for naming, construction, inheritance, configuration, registration,
  error handling, and testing.
- Use history when the intent or compatibility of a change is suspicious and cannot be established from current code.

Cite the exact existing file and symbol for a duplication claim. Briefly state search coverage in the summary when no
overlap was found rather than producing repetitive "nothing found" comments.

Run focused, read-only validation when it can confirm or reject a suspected issue. Do not turn review into
implementation work.

## Review by risk

Prioritize defects that can affect users, data, scientific or business results, security, or reproducibility. Trace
values and state through changed paths, especially for silent failures:

- **Shape and data semantics:** axes, dimensions, units, boundaries, broadcasting, aggregation, filtering,
  normalization, and missing data.
- **State, compatibility, and reproducibility:** seeds, caches, object reuse, hidden state, aliasing, in-place mutation,
  and changes that silently reinterpret existing data, configuration, checkpoints, or persisted state.
- **Divergent execution paths:** training/evaluation, sync/async, success/error, ordering, lifecycle, and concurrency.
- **Mathematical integrity:** gradients, detachment, precision, numerical stability, statistics, and data leakage.

Also consider security, authorization, validation, and compatibility when relevant to the change.

Skip impossible or explicitly out-of-scope inputs unless they can affect correctness or security. Do not report
linter-detectable style trivia unless it exposes a real maintainability problem or style review is requested.

## Evaluate design proportionally

- **Reuse:** Verify duplication against an exact existing symbol. Apply DRY to duplicated knowledge, not merely similar
  syntax.
- **Fit and extensibility:** Judge repository consistency and the ability to accommodate evidenced, foreseeable variants
  separately.
- **Readability and changeability:** Ask whether the behavior is understandable now and safely modifiable later.
- **Proportionality:** Flag hardcoding, verbosity, or abstraction only when it creates a concrete maintenance cost.
  Accept reasonable YAGNI choices.
- **Tests:** Check that changed behavior and bug regressions are covered without testing implementation details.

Treat design concerns as non-blocking unless they expose an actual correctness problem. Apply repository requirements
when judging test coverage.

## Apply a strict finding threshold

Report a finding only when all of these are present:

1. A precise changed-code location.
2. A reachable failure or concrete maintenance cost.
3. A meaningful consequence.
4. Supporting evidence.

Give a practical correction when it is not obvious.

Do not report untouched pre-existing problems, vague suspicions, personal preferences, resolved review comments, or
speculative future needs. If an uncertainty is material but unconfirmed, label it as a residual risk or question, not a
finding.

## Deliver the review

Lead with findings, ordered by severity:

- **Blocking:** Must be fixed before merge because it causes incorrect behavior, corruption, security exposure, broken
  reproducibility, or another concrete failure.
- **Worth noting:** Actionable but non-blocking design, readability, duplication, or test concern.

For each finding, give the location, problem, consequence, and evidence. Attach comments to the narrowest useful lines
when the review surface supports inline comments.

If no actionable issues remain, say so plainly and state that the change is ready from the review perspective. Do not
invent a finding to justify the review. List material residual risks or validation gaps separately from confirmed issues.

## Context efficiency

- Never print an entire large source file when targeted symbols or excerpts suffice.
- Download external files to `/tmp`, then inspect with `rg -n -C` or narrow `sed` ranges.
- Default to at most 200 lines from a file per tool call.
- Redirect verbose command output to a file and inspect only failures, matches, and final summaries.
- Do not reread unchanged source. Maintain a compact evidence table.
- Do not infer current-session actions from pre-existing repository or `/tmp` artifacts.
