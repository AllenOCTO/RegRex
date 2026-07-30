---
name: code-review
description: Perform evidence-based code reviews of pull requests, branches, commits, patches, or working-tree changes. Use when asked to review code, re-review changes after feedback, assess whether a change is ready to merge, inspect a diff for bugs or maintainability problems, or verify that prior review findings were addressed.
---

# Code Review

Review the change as a coding agent with repository and version-control access. Inspect the actual code and history; do
not infer repository facts from the diff alone. Prefer a small number of actionable findings over speculative or
exhaustive commentary.

Use `git`, `gh`, and the repository filesystem directly when they are available. Do not rely on guesswork or only the
diff shown in the prompt. If a named tool is unavailable, use an equivalent tool without skipping the investigation.

## Establish the review scope

1. Read the applicable repository guidance, including `AGENTS.md` and any instructions nearer the changed files.
2. Use `git status`, `git log`, `git merge-base`, and `git diff` as appropriate to identify the base, head, complete
   change, and surrounding history. Use the merge base so unrelated local or branch changes do not distort the review.
3. For a GitHub pull request, use `gh pr view`, `gh pr diff`, `gh pr checks`, and `gh api` as needed to inspect its
   description, linked context, commits, checks, reviews, and inline review threads.
4. Read previous review findings before a re-review. Treat them as hypotheses to verify against the current head. Do not
   repeat resolved or outdated findings.

Remain read-only unless the user separately asks for fixes or other mutations.

## Build repository evidence

Before making architecture, duplication, or convention claims:

- Search the repository for overlapping functions, classes, utilities, configuration, and tests. Start with `rg` or
  `git grep`; use `git log -p`, `git blame`, or `gh search code` when history or remote code search would add evidence.
- Inspect comparable modules to learn established naming, construction, inheritance, configuration, registration,
  error-handling, and testing patterns.
- Use history when intent, compatibility, or a suspicious change cannot be established from the current tree.
- Cite the exact existing file and symbol for a duplication claim. Never claim reinvention based only on resemblance or
  intuition.
- Briefly state the search coverage in the review summary when no overlap was found, rather than producing repetitive
  "nothing found" comments.

Run focused, read-only validation when it can confirm or reject a suspected issue. Do not turn a review into
implementation work.

## Review by risk

Prioritize defects that can affect users, data, scientific or business results, security, or reproducibility. Trace
values and state through the changed paths rather than checking only surface style.

Hunt especially for silent correctness failures:

- wrong axes, dimensions, units, indexes, boundaries, or broadcasting;
- stochastic operations made unintentionally deterministic by seeds, caches, or object reuse;
- nondeterminism or hidden state that breaks reproducibility;
- in-place mutation, aliasing, cache invalidation, or shared-state corruption;
- mismatched training/evaluation, synchronous/asynchronous, or success/error branches;
- gradient breaks, detachment, precision loss, unstable math, or accumulating numerical error;
- incorrect statistics, leakage, aggregation, normalization, filtering, or missing-data behavior;
- concurrency, ordering, lifecycle, authorization, or validation errors when relevant;
- compatibility changes that silently reinterpret existing data, configuration, or persisted state.

Also evaluate:

- **Reuse:** Does new code duplicate an existing component that should be reused or extended?
- **Repository fit:** Does it follow the patterns used by comparable code?
- **Extensibility:** Would an evidenced, foreseeable variant require a rewrite rather than a parameter or localized
  extension?
- **Readability:** Can a maintainer understand the behavior and rationale, and safely change it later, from names,
  structure, types, tests, and comments that explain why?
- **Overfit design:** Is logic unnecessarily hardcoded to the current example?
- **Verbosity:** Do code, comments, indirection, or abstractions add more complexity than the task requires?
- **Tests:** Do tests cover the changed behavior and the failure mode of any bug fix without overfitting to
  implementation details?

Judge extensibility proportionally. Do not request base classes, subclass hooks, generic interfaces, or new abstractions
solely for hypothetical future cases. Accept reasonable YAGNI choices and repository-consistent simple designs.

Skip production-hardening concerns for impossible or explicitly out-of-scope inputs unless they can affect correctness,
security, or results. Do not report linter-detectable style trivia unless it exposes a real maintainability problem or
the user explicitly requests style review.

## Validate each finding

Report an issue only when all of these are available:

1. A precise location in the changed code.
2. The concrete behavior that is wrong or needlessly difficult.
3. Why it matters in a realistic execution or maintenance scenario.
4. Evidence from control flow, data flow, tests, documentation, history, or an existing symbol.
5. A practical direction for resolving it when the remedy is not obvious.

Do not report:

- pre-existing problems untouched by the change, except when the change newly exposes them;
- vague concerns without a reachable failure or concrete maintenance cost;
- duplication without a verified existing match;
- preferences presented as correctness requirements;
- resolved prior-review comments;
- speculative abstractions or defensive checks with no plausible need.

## Deliver the review

Lead with findings, ordered by severity:

- **Critical:** Must be fixed before merge, such as correctness bugs, silent corruption, wrong math, security
  vulnerabilities, or reproducibility failures.
- **Worth noting:** Non-blocking but actionable duplication, poor fit or extensibility, readability gaps, overfit
  design, unnecessary complexity, or meaningful test gaps.

For each finding, give the location, problem, consequence, and supporting evidence. Keep comments concise and attach
them to the narrowest useful lines when the review surface supports inline comments.

If no actionable issues remain, say so plainly. Do not invent a finding to justify the review. Mention residual risks or
validation gaps only when they are material, and clearly distinguish them from confirmed issues.
