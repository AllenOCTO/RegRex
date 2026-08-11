---
name: gh-stacked-prs
description: Create, submit, update, inspect, and merge dependent GitHub pull requests with the `gh stack` CLI. Use when changes should be split into ordered, reviewable PRs; when creating branches whose PR bases must follow their prerequisites; when responding to review feedback in a stack; or when asked to sync, rebase, navigate, inspect, repair, or merge an existing GitHub PR stack.
---

# GitHub Stacked PRs

Use `gh stack` for changes that must land in order. Keep independent changes in separate, non-stacked PRs. In RegRex,
base ordinary development stacks on `dev`; reserve `main` for the release workflow.

## Establish scope and state

1. Read `AGENTS.md`, `CONTRIBUTING.md`, and instructions applicable to the changed files.
2. Inspect `git status --short`, the current branch, remotes, and recent history. Preserve unrelated user changes and
   stage paths explicitly; never use `git add -A` in a dirty worktree.
3. Check `gh auth status` and `gh extension list` before relying on GitHub state. If `gh stack` is unavailable, ask
   before installing it with `gh extension install github/gh-stack`.
4. Run `gh stack view` when the current branch may already belong to a stack. Local stack metadata is in
   `.git/gh-stack`; never edit it manually.
5. State the proposed bottom-to-top layers and their dependency boundaries before changing branches. For a large or
   cross-cutting design, obtain the design alignment required by `AGENTS.md` before implementation.

Use a stack only where every upper layer genuinely depends on the layer below. Each layer must remain focused,
reviewable, tested for its own behavior, and understandable even though it cannot merge before its parent.

## Create a stack

Start from an up-to-date `dev` unless the user names another trunk:

```bash
git switch dev
git pull --ff-only
gh stack init --base dev feat/foundation
```

Implement and commit the bottom layer first. Use Conventional Commit subjects under 72 characters and explicitly
stage only that layer's files:

```bash
git add -- path/to/file path/to/test
git commit -m "feat: add foundation"
gh stack add feat/dependent-layer
```

Repeat implementation, focused validation, explicit staging, and committing from bottom to top. `gh stack add` must
run from the current top branch. Prefer project branch names such as `feat/description`, `fix/description`, or
`refactor/description`.

To adopt already-created linear branches, list them bottom to top:

```bash
gh stack init --base dev feat/foundation feat/dependent-layer
```

Do not adopt branches until their ancestry and intended order have been verified with `git log --graph` and
`git merge-base`.

## Validate and submit

Before submission, inspect every layer rather than only the aggregate top-branch diff:

```bash
gh stack view
git diff dev...feat/foundation
git diff feat/foundation...feat/dependent-layer
```

Run focused tests and checks appropriate to each layer. Apply the repository review checklist: scope, reuse,
integration with existing structure, self-review, tests, documentation, CI, and AI/agent disclosure.

Submit non-interactively as drafts unless the user explicitly requests ready-for-review PRs:

```bash
gh stack submit --auto
# Explicit ready-for-review request only:
gh stack submit --auto --open
```

After submission, inspect every PR with `gh pr view`. Set an accurate Conventional Commit title and replace generated
text with `.github/PULL_REQUEST_TEMPLATE.md`. In each body:

- Explain what changed, why, validation evidence, risks, compatibility, and deferred work.
- Add a **Stack** section listing every PR bottom to top, marking the current layer and required merge order.
- State that the PR base is its immediate prerequisite branch, or `dev` for the bottom layer.
- Disclose Codex or other agent assistance and request a GitHub Copilot review.

Verify the final bases and URLs with `gh stack view` or `gh stack view --json`. Report the stack bottom to top, PR
state, validation performed, and any blocked checks.

## Update a stack

Navigate with `gh stack bottom`, `down`, `up`, `top`, or `switch`. When review feedback changes a lower layer:

1. Move to that branch, make the focused change, test it, and commit it.
2. Run `gh stack rebase` to cascade the change upward.
3. Run the relevant tests for affected upper layers.
4. Run `gh stack push`, then verify PR bases, diffs, and checks.

Use `gh stack sync` after a prerequisite merges or to reconcile an unchanged stack with GitHub. Do not pass `--prune`
unless deleting merged local branches is explicitly intended and the targets have been checked.

For rebase conflicts, inspect the conflict and resolve it normally, stage only resolved files, then run
`gh stack rebase --continue`. Use `gh stack rebase --abort` if the correct resolution is uncertain. Do not begin a
second Git rebase or edit stack metadata during an interrupted stack rebase.

Use `gh stack modify` only when the user asks to restructure a stack or the agreed layer boundaries changed. It
requires a clean, linear worktree. Preview drop, fold, insert, rename, or reorder operations carefully, then rerun
`gh stack submit` to synchronize PR structure.

## Merge or remove a stack

Treat merging, queueing, and unstacking as explicit external actions. Do not run `gh stack merge`,
`gh stack unstack`, or `gh stack unstack --local` unless the user asks for that outcome.

Before a requested merge:

1. Resolve the exact stack or target PR and show its bottom-to-top order.
2. Confirm all selected PRs are open, non-draft, approved as required, and passing required checks.
3. Confirm the requested merge extent and repository merge method. RegRex normally squash-merges ordinary PRs.
4. Run the scoped command, such as `gh stack merge <pr-number> --squash`, and report the result.

After lower layers merge, run `gh stack sync`, verify that the next open PR now targets `dev`, and recheck its diff.

## Command guide

- Inspect: `gh stack view [--short|--json]`
- Check out local or remote: `gh stack checkout [stack|PR|URL|branch]`
- Push branches only: `gh stack push`
- Push and create/update PRs: `gh stack submit [--auto] [--open]`
- Fetch, rebase, push, sync, and optionally prune: `gh stack sync [--prune]`
- Rebase all or part: `gh stack rebase [--downstack|--upstack|--no-trunk]`
- Restructure interactively: `gh stack modify`
- Link externally managed branches/PRs bottom to top: `gh stack link --base dev ...`
- Merge through a target: `gh stack merge [stack|PR] [--squash]`
- Remove stack tracking: `gh stack unstack [stack] [--local]`

Consult `gh stack <command> --help` for the installed extension's current flags instead of assuming that remembered
CLI details are current.
