#!/usr/bin/env bash
# Write to the GitHub Pages branch without serializing every writer behind one queue.
#
# Production deploys (mike) and per-PR previews push to the same branch. Each writer
# retries against the latest remote state instead of sharing an Actions concurrency
# group, because a shared group keeps only one pending job and silently cancels the rest.
#
# Usage:
#   pages_branch.sh push PAGES_DIR
#       Push the checked-out branch, rebasing onto the remote after a rejection.
#   pages_branch.sh publish-preview PAGES_DIR NAME SITE_DIR KIND COMMIT_SHA
#       Replace previews/NAME with SITE_DIR. KIND is "source" or "executed". A source
#       build never replaces an executed build of the same commit.
#   pages_branch.sh delete-preview PAGES_DIR NAME
#       Remove previews/NAME.
#   pages_branch.sh wait-build PAGES_DIR COMMIT_SHA
#       Request a Pages build and wait until a build containing COMMIT_SHA is live.
#   pages_branch.sh share-preview PAGES_DIR PR_NUMBER PREVIEW_URL HEAD_SHA CHANGED
#       Wait for the public preview marker before posting its kind and URL on the PR.
#   pages_branch.sh comment PR_NUMBER BODY
#       Create or update the single docs-preview comment on a pull request.
#
# Preview and push commands write changed=true|false and commit_sha to $GITHUB_OUTPUT
# when it is set. PAGES_PUSH_ATTEMPTS and PAGES_RETRY_DELAY tune the retry loop.

set -euo pipefail

readonly MARKER_FILE=".preview-build"
readonly COMMENT_MARKER="<!-- regrex-docs-preview -->"
attempts="${PAGES_PUSH_ATTEMPTS:-5}"
retry_delay="${PAGES_RETRY_DELAY:-3}"

die() {
  echo "pages_branch: $*" >&2
  exit 1
}

set_output() {
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "$1=$2" >> "$GITHUB_OUTPUT"
  fi
}

current_branch() {
  git -C "$1" symbolic-ref --quiet --short HEAD || die "$1 must have a branch checked out"
}

validate_preview_name() {
  [[ "$1" =~ ^pr-[0-9]+$ ]] || die "preview name must have pr-N form, got '$1'"
}

push_branch() {
  local pages=$1 branch
  branch="$(current_branch "$pages")"
  for ((attempt = 1; attempt <= attempts; attempt++)); do
    if git -C "$pages" push --quiet origin "HEAD:$branch"; then
      set_output changed true
      set_output commit_sha "$(git -C "$pages" rev-parse HEAD)"
      return 0
    fi
    echo "Push rejected (attempt $attempt/$attempts); rebasing onto origin/$branch" >&2
    git -C "$pages" pull --quiet --rebase origin "$branch" \
      || die "could not rebase $branch onto origin/$branch; resolve the conflict and redeploy"
    sleep "$retry_delay"
  done
  die "could not push $branch after $attempts attempts"
}

# Re-apply a preview change on top of the latest remote branch until the push succeeds.
# Redoing the change, rather than rebasing it, keeps concurrent writers to the same
# preview directory conflict-free and re-checks the executed-build guard each time.
update_preview() {
  local pages=$1 name=$2 site=${3:-} kind=${4:-} sha=${5:-} branch target existing message
  branch="$(current_branch "$pages")"
  target="previews/$name"
  for ((attempt = 1; attempt <= attempts; attempt++)); do
    git -C "$pages" fetch --quiet origin "$branch"
    git -C "$pages" reset --quiet --hard "origin/$branch"

    if [[ -n "$site" && "$kind" == "source" && -f "$pages/$target/$MARKER_FILE" ]]; then
      existing="$(< "$pages/$target/$MARKER_FILE")"
      if [[ "$existing" == "executed $sha" ]]; then
        echo "Keeping the executed preview of $sha at $target"
        set_output changed false
        return 0
      fi
    fi

    rm -rf "${pages:?}/$target"
    if [[ -n "$site" ]]; then
      mkdir -p "$pages/$target"
      cp -a "$site/." "$pages/$target/"
      printf '%s %s\n' "$kind" "$sha" > "$pages/$target/$MARKER_FILE"
      message="docs: publish $kind preview $name for $sha"
    else
      message="docs: delete preview $name"
    fi
    # The hard reset above left only this change in the worktree.
    git -C "$pages" add --all .
    if git -C "$pages" diff --cached --quiet; then
      echo "$target already matches the requested state"
      set_output changed false
      return 0
    fi
    git -C "$pages" commit --quiet -m "$message"
    if git -C "$pages" push --quiet origin "HEAD:$branch"; then
      set_output changed true
      set_output commit_sha "$(git -C "$pages" rev-parse HEAD)"
      return 0
    fi
    echo "Push rejected (attempt $attempt/$attempts); retrying on the latest $branch" >&2
    sleep "$retry_delay"
  done
  die "could not update $target after $attempts attempts"
}

wait_build() {
  local pages=$1 expected=$2 branch latest commit status
  branch="$(current_branch "$pages")"
  gh api --method POST "repos/$GITHUB_REPOSITORY/pages/builds" > /dev/null
  sleep 2
  for _ in {1..60}; do
    latest="$(gh api "repos/$GITHUB_REPOSITORY/pages/builds/latest")"
    commit="$(jq -r .commit <<< "$latest")"
    status="$(jq -r .status <<< "$latest")"
    if [[ "$commit" == "$expected" ]]; then
      case "$status" in
        built) return 0 ;;
        errored) die "GitHub Pages build of $expected failed" ;;
      esac
    elif [[ "$status" == "built" ]]; then
      # Another writer pushed after us; a later build that contains our commit is live too.
      git -C "$pages" fetch --quiet origin "$branch"
      if git -C "$pages" merge-base --is-ancestor "$expected" "$commit" 2> /dev/null; then
        return 0
      fi
    fi
    sleep 5
  done
  die "timed out waiting for a GitHub Pages build containing $expected"
}

share_preview() {
  local pages=$1 pr=$2 url=$3 sha=$4 changed=$5 expected served marker_url body attempt
  [[ "$changed" == "true" || "$changed" == "false" ]] || die "preview changed must be true or false"
  validate_preview_name "pr-$pr"
  expected="$(< "$pages/previews/pr-$pr/$MARKER_FILE")"
  [[ "$expected" == "source $sha" || "$expected" == "executed $sha" ]] \
    || die "preview pr-$pr has unexpected provenance '$expected' for head $sha"

  # A Pages build of a later gh-pages commit can deliver this preview. The live
  # marker identifies the actual artifact even when overlapping builds were cancelled.
  marker_url="${url%/}/$MARKER_FILE"
  # A workflow-token push needs an explicit build, even if a previous build
  # of the same revision is already serving this marker.
  if [[ "$changed" == true ]]; then
    gh api --method POST "repos/$GITHUB_REPOSITORY/pages/builds" > /dev/null
  fi
  for attempt in {1..60}; do
    if served="$(curl --fail --silent --show-error --max-time 5 \
      "$marker_url?head=$sha&poll=$EPOCHSECONDS-$attempt")"; then
      if [[ "$served" == "$expected" || "$served" == "executed $sha" ]]; then
        if [[ "$served" == "executed $sha" ]]; then
          body="**Docs preview** with executed tutorials for \`$sha\`: $url"
        else
          body="**Docs preview** (source only, tutorials not executed) for \`$sha\`: $url

Add the \`docs-preview\` label to execute the tutorials on Beaker; the executed site replaces this one at the same URL."
        fi
        upsert_comment "$pr" "$body"
        echo "Docs preview: $url" >> "$GITHUB_STEP_SUMMARY"
        return 0
      fi
    fi
    if [[ "$attempt" == 1 && "$changed" == false ]]; then
      # A previous push may have succeeded but its deployment failed.
      gh api --method POST "repos/$GITHUB_REPOSITORY/pages/builds" > /dev/null
    fi
    sleep 5
  done
  die "timed out waiting for '$expected' at $marker_url"
}

upsert_comment() {
  local pr=$1 body=$2 comment_id
  [[ "$pr" =~ ^[0-9]+$ ]] || die "PR number must be numeric, got '$pr'"
  body="$COMMENT_MARKER"$'\n'"$body"
  comment_id="$(gh api --paginate "repos/$GITHUB_REPOSITORY/issues/$pr/comments" \
    --jq ".[] | select(.user.login == \"github-actions[bot]\" and (.body | startswith(\"$COMMENT_MARKER\"))) | .id")"
  comment_id="${comment_id%%$'\n'*}"
  if [[ -n "$comment_id" ]]; then
    gh api --method PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$comment_id" \
      -f body="$body" > /dev/null
  else
    gh api --method POST "repos/$GITHUB_REPOSITORY/issues/$pr/comments" -f body="$body" > /dev/null
  fi
}

command="${1:-}"
shift || true
case "$command" in
  push)
    [[ $# -eq 1 ]] || die "usage: push PAGES_DIR"
    push_branch "$1"
    ;;
  publish-preview)
    [[ $# -eq 5 ]] || die "usage: publish-preview PAGES_DIR NAME SITE_DIR KIND COMMIT_SHA"
    validate_preview_name "$2"
    [[ "$4" == "source" || "$4" == "executed" ]] || die "KIND must be source or executed, got '$4'"
    [[ "$5" =~ ^[0-9a-f]{40}$ ]] || die "COMMIT_SHA must be a full lowercase SHA, got '$5'"
    [[ -f "$3/index.html" ]] || die "$3 has no index.html; pass the rendered site directory"
    [[ -z "$(find "$3" -type l -print -quit)" ]] || die "$3 contains symbolic links; refusing to publish"
    update_preview "$1" "$2" "$3" "$4" "$5"
    ;;
  delete-preview)
    [[ $# -eq 2 ]] || die "usage: delete-preview PAGES_DIR NAME"
    validate_preview_name "$2"
    update_preview "$1" "$2"
    ;;
  wait-build)
    [[ $# -eq 2 ]] || die "usage: wait-build PAGES_DIR COMMIT_SHA"
    wait_build "$1" "$2"
    ;;
  share-preview)
    [[ $# -eq 5 ]] || die "usage: share-preview PAGES_DIR PR_NUMBER PREVIEW_URL HEAD_SHA CHANGED"
    share_preview "$1" "$2" "$3" "$4" "$5"
    ;;
  comment)
    [[ $# -eq 2 ]] || die "usage: comment PR_NUMBER BODY"
    upsert_comment "$1" "$2"
    ;;
  *)
    die "unknown command '${command}'; expected push, publish-preview, delete-preview, wait-build, share-preview or comment"
    ;;
esac
