#!/usr/bin/env bash
# setup.sh - assemble the CUDA-compat PyTorch-for-SAIL source tree.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PATCH_DIR="$REPO_ROOT/patches"

# Assemble in the original pytorch/ checkout unless WORK explicitly selects another parent directory.
WORK="${WORK:-$REPO_ROOT}"
UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/t-head/pytorch-for-sail.git}"
UPSTREAM_BRANCH="${UPSTREAM_BRANCH:-v2.14.1}"
# Default to the gitlink pinned by the deployment repo (submodule "pytorch").
# Set FOLLOW_UPSTREAM=1 to track the latest branch tip instead of the pin.
FOLLOW_UPSTREAM="${FOLLOW_UPSTREAM:-0}"

ensure_clean_checkout() {
    local state worktree_status
    for state in rebase-apply rebase-merge MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD; do
        if [ -e "$(git rev-parse --git-path "$state")" ]; then
            echo "ERROR: unfinished Git operation ($state); resolve it before setup." >&2
            exit 1
        fi
    done
    worktree_status="$(git status --porcelain --untracked-files=normal --ignore-submodules="${1:-none}")"
    if [ -n "$worktree_status" ]; then
        echo "ERROR: pytorch worktree is not clean; preserve local changes before setup." >&2
        exit 1
    fi
}

mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
PYTORCH_DIR="$WORK/pytorch"

if [ -e "$PYTORCH_DIR/.git" ]; then
    echo "Reusing existing pytorch checkout at $PYTORCH_DIR"
    cd "$PYTORCH_DIR"
    ensure_clean_checkout
else
    # Use a full clone for historical pins; do not overwrite files or share reference repository objects.
    if [ "$WORK" = "$REPO_ROOT" ]; then
        echo "Initializing pinned submodule pytorch in the original repository"
        if ! git -C "$REPO_ROOT" submodule update --init -- pytorch; then
            echo "ERROR: submodule initialization failed; existing files were not removed." >&2
            exit 1
        fi
    else
        echo "Assembling in the explicitly specified directory: $PYTORCH_DIR"
        if ! git clone --no-recurse-submodules "$UPSTREAM_URL" "$PYTORCH_DIR"; then
            echo "ERROR: clone failed; check the target directory and network. Existing files were not removed." >&2
            exit 1
        fi
    fi
    cd "$PYTORCH_DIR"
fi

# Resolve the base commit: the pinned gitlink by default, or the latest
# branch tip when FOLLOW_UPSTREAM=1.  Never fall back to cached or local
# development commits.
if [ "$FOLLOW_UPSTREAM" = "1" ]; then
    echo "Fetching latest $UPSTREAM_URL branch $UPSTREAM_BRANCH (FOLLOW_UPSTREAM=1)"
    if ! git fetch --no-tags --no-recurse-submodules "$UPSTREAM_URL" "refs/heads/$UPSTREAM_BRANCH"; then
        echo "ERROR: upstream fetch failed; refusing to use an older local commit." >&2
        exit 1
    fi
    UPSTREAM_HEAD="$(git rev-parse --verify 'FETCH_HEAD^{commit}')"
else
    UPSTREAM_HEAD="$(git -C "$REPO_ROOT" rev-parse --verify 'HEAD:pytorch' 2>/dev/null \
        || git -C "$REPO_ROOT" rev-parse --verify ':pytorch')"
    if ! git cat-file -e "$UPSTREAM_HEAD^{commit}" 2>/dev/null; then
        echo "Fetching pinned commit $UPSTREAM_HEAD from $UPSTREAM_URL"
        if ! git fetch --no-tags --no-recurse-submodules "$UPSTREAM_URL" "$UPSTREAM_HEAD"; then
            echo "ERROR: cannot fetch pinned commit $UPSTREAM_HEAD." >&2
            exit 1
        fi
    fi
fi
echo "Upstream base commit: $UPSTREAM_HEAD"

# Use only this fetch result as the checkout and patch base.
ensure_clean_checkout
if ! git checkout --detach "$UPSTREAM_HEAD"; then
    echo "ERROR: cannot check out target commit $UPSTREAM_HEAD" >&2
    exit 1
fi
# Submodules may still be at old gitlinks after switching the parent revision.
# Their local changes were checked above; synchronize their revisions below.
ensure_clean_checkout all

# Check all pure-diff patches before applying and staging; do not create commits.
echo "Applying compat patches from $PATCH_DIR"
if ! git apply --check --index "$PATCH_DIR"/*.patch; then
    echo "ERROR: compat patches do not apply to upstream base $UPSTREAM_HEAD; inspect the failure before retrying." >&2
    exit 1
fi
git apply --index "$PATCH_DIR"/*.patch
echo "Compat patches applied to the worktree and index; no commits were created."

# Initialize dependencies at the assembled gitlinks, not a reference worktree.
# Keep submodule gitdirs independent of any local reference repository.
echo "Syncing and updating submodules (this may take a while)"
git submodule sync --recursive
git submodule update --init --recursive

# Verify that all nested dependencies match the assembled gitlinks before conversion.
SUBMODULE_STATUS="$(git submodule status --recursive)"
printf '%s\n' "$SUBMODULE_STATUS"
while IFS= read -r line; do
    case "$line" in
        ""|" "*) ;;
        *) echo "ERROR: submodule is uninitialized, differs from its pinned commit, or has a conflict: $line" >&2; exit 1 ;;
    esac
done <<< "$SUBMODULE_STATUS"

echo ""
echo "Source tree ready: $PYTORCH_DIR"
echo "Upstream: $UPSTREAM_URL branch $UPSTREAM_BRANCH"
echo "Upstream base commit: $UPSTREAM_HEAD"
echo "HEAD: $(git -C "$PYTORCH_DIR" rev-parse HEAD)"
