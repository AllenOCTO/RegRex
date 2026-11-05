---
name: gh-stacked-prs
description: >-
  Create and manage dependent GitHub pull-request stacks with `gh stack`.
  Use when an upper PR depends on code introduced by a lower PR, or when
  creating, submitting, inspecting, rebasing, syncing, restructuring, or
  merging an existing stack. Do not stack changes that can merge independently.
---

# GitHub Stacked PRs

Use `gh stack` for changes that must land in order. Keep independent changes in separate PRs.

In RegRex, base ordinary development stacks on `dev`; reserve `main` for releases.

## Decide the stack

Stack only when an upper layer genuinely depends on a lower layer. Prefer the smallest number of independently reviewable layers.

Before changing branches, state the proposed stack bottom to top and what each layer adds.

## Inspect first

* Apply repository guidance already supplied in the session. Open `CONTRIBUTING.md` or PR instructions only when their mechanics are needed and have not already been supplied.
* Inspect `git status --short`, current branch, and relevant history.
* Preserve unrelated working-tree changes.
* Stage paths explicitly; never use `git add -A` in a dirty worktree.
* Check `gh auth status`.
* Check `gh extension list`. If `github/gh-stack` is unavailable, ask before installing it with
  `gh extension install github/gh-stack`.
* Run `gh stack view` when the current branch may already belong to a stack.
* Never edit `.git/gh-stack` manually.

## Create

Start from an up-to-date `dev` unless another trunk is requested:

```bash
git switch dev
git pull --ff-only
gh stack init --base dev feat/foundation
```

Implement, test, explicitly stage, and commit the bottom layer first:

```bash
git add -- path/to/file path/to/test
git commit -m "feat: add foundation"
gh stack add feat/dependent-layer
```

Repeat bottom to top. `gh stack add` runs from the current top branch.

To adopt existing linear branches, verify ancestry first, then list them bottom to top:

```bash
gh stack init --base dev feat/foundation feat/dependent-layer
```

## Validate

Review each layer independently, not only the aggregate top diff:

```bash
git diff --stat dev...feat/foundation
git diff --stat feat/foundation...feat/dependent-layer
```

Then cover each layer's changed hunks in bounded, targeted excerpts. Run the tests/checks appropriate to each layer and follow repository review requirements.

## Submit

For agent-driven submission:

```bash
gh stack submit --auto
```

This avoids the interactive editor and creates new PRs as drafts. Use `--open` only when ready-for-review PRs are explicitly requested.

After submission, inspect each PR with `gh pr view`.

Each PR must:

* use the repository PR template;
* explain its change and validation;
* include required agent disclosure/review requests;
* contain a **Stack** section listing PRs bottom to top, marking the current PR and merge order.

Verify final bases and URLs with `gh stack view` or `gh stack view --json`.

## Update

When a lower layer changes:

1. Edit and test that layer.
2. Commit the focused change.
3. Run `gh stack rebase` and `gh stack push`
4. Retest affected upper layers and verify their diffs.

Use `gh stack sync` to reconcile with remote/trunk state, especially after prerequisite PRs merge.

During rebase conflicts, resolve and stage only the intended files, then use:

```bash
gh stack rebase --continue
```

Abort with `gh stack rebase --abort` when the correct resolution is uncertain. Do not start another Git rebase or edit stack metadata during an interrupted stack rebase.

Use `gh stack modify` only when the requested stack structure changes.

## Merge or unstack

Humans merge PRs and decide review disagreements. Never run `gh stack merge`.
Unstack only when explicitly requested.

For a human merge handoff, identify the bottom-to-top merge order and report approvals,
required checks, and unresolved threads. Follow `CONTRIBUTING.md` for thread resolution.

After lower layers merge, run `gh stack sync`, verify the next PR now targets `dev`, and recheck its diff.

Use `gh stack <command> --help` when an exact current flag or behavior remains unresolved.
