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

1. Apply repository guidance already supplied in the session. Load a nearer instruction file only when it applies and has not already been supplied.
2. Establish the base, head, ancestry, changed paths, and diff size. Start with `git status`, `git diff --stat` or `--name-only`, and relevant history; then cover the complete diff in bounded, targeted hunks.
3. For a GitHub PR, inspect its purpose, checks, prior reviews, and inline threads with `gh` when available.
4. During a re-review, verify previous findings against the current head. Do not repeat resolved or outdated findings.
   Flag agent-resolved threads without a verified, pushed fix or requested addition and a cited commit.
   Questions, clarification, partial fixes, and pushback stay open for a human decision; respect recorded human resolutions.
5. For changes to public APIs, CLI, configuration, docs, tutorials, errors, or help, trace the affected workflows in
   [personas.md](personas.md). Report concrete usability conflicts; do not produce a checklist for every profile.

## Build repository evidence

Before making a design, consistency, or duplication claim:

- Search existing implementations, configuration, and tests only as needed to test the concrete concern.
- Inspect comparable modules when their construction, inheritance, configuration, registration, error handling, or testing conventions are material to the concern.
- Use history only when current code cannot establish intent or compatibility.

Cite the exact existing file and symbol for a duplication claim. Briefly state search coverage in the summary when no
overlap was found rather than producing repetitive "nothing found" comments.

Run focused, read-only validation when it can confirm or reject a suspected issue. Do not turn review into implementation work.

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

- **Reuse:** Verify duplication against an exact existing symbol. Apply DRY to duplicated knowledge, not merely similar syntax.
- **Fit and extensibility:** Judge repository consistency and the ability to accommodate evidenced, foreseeable variants separately.
- **Readability and changeability:** Ask whether the behavior is understandable now and safely modifiable later.
- **Proportionality:** Flag hardcoding, verbosity, or abstraction only when it creates a concrete maintenance cost. Accept reasonable YAGNI choices.
- **Tests:** Check that changed behavior and bug regressions are covered without testing implementation details.

For public API work, use the current design decisions, including later decision comments, rather than superseded examples.
Check live-object ownership and export limits, side-effect-free previews, isolated runs, and Python/CLI equivalence for exportable recipes.
For prompt or skill changes, check brevity, activation scope, and missing exceptions against realistic requests.

Treat design concerns as non-blocking unless they expose an actual correctness problem. Apply repository requirements when judging test coverage.

## Apply a strict finding threshold

Report a finding only when all of these are present:

1. A precise changed-code location.
2. A reachable failure or concrete maintenance cost.
3. A meaningful consequence.
4. Supporting evidence.

Give a practical correction when it is not obvious.

Do not report untouched pre-existing problems, vague suspicions, personal preferences, resolved review comments, or
speculative future needs. If an uncertainty is material but unconfirmed, label it as a residual risk or question, not a finding.

## Deliver the review

Lead with findings, ordered by severity:

- **Blocking:** Must be fixed before merge because it causes incorrect behavior, corruption, security exposure, broken
  reproducibility, or another concrete failure.
- **Worth noting:** Actionable but non-blocking design, readability, duplication, or test concern.

For each finding, give the location, problem, consequence, and evidence. Attach comments to the narrowest useful lines when the review surface supports inline comments.

If no actionable issues remain, say so plainly and state that the change is ready from the review perspective. Do not
invent a finding to justify the review. List material residual risks or validation gaps separately from confirmed issues.

## Context efficiency

- Keep a compact evidence table of paths, symbols, revisions, checks, and unresolved questions.
- Do not reread unchanged instructions or source already represented in that table.
- Keep ordinary excerpts and command results near 200 lines or 4,000 tokens; split complete-diff coverage into bounded hunks.
- Return one substantial excerpt, diff, log, or test result at a time; never combine an instruction read with one.
- Redirect verbose output to a temporary file, then inspect only relevant matches, failures, or summaries.
- Every additional search, read, history query, or test must resolve a specific review question.
