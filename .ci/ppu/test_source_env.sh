#!/usr/bin/env bash
# Source from test entry points to unpack sources from the same build as the wheel and enter the source tree.
set -euo pipefail

PPU_CI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPU_DEPLOY_ROOT="$(cd "$PPU_CI_DIR/../.." && pwd)"
if [[ -f "$PPU_DEPLOY_ROOT/scripts/setup.sh" ]]; then
    export WHEEL_DIR="${WHEEL_DIR:-$PPU_CI_DIR/wheelhouse}"
    WHEEL_DIR="$(cd "$WHEEL_DIR" && pwd)"
    export PPU_UPSTREAM_COMMIT="$(cat "$WHEEL_DIR/ppu-source-commit")"
    if [[ ! "$PPU_UPSTREAM_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
        echo "[test-source] Invalid upstream commit: $PPU_UPSTREAM_COMMIT" >&2
        exit 1
    fi
    (cd "$WHEEL_DIR" && sha256sum -c ppu-test-source.sha256)
    PPU_SOURCE_ROOT="$PPU_DEPLOY_ROOT/pytorch"
    if [[ -e "$PPU_SOURCE_ROOT" ]]; then
        # Preserve existing sources and never delete user files.
        if [[ ! -f "$PPU_SOURCE_ROOT/.ppu-test-source-commit" ]] || \
            [[ "$(cat "$PPU_SOURCE_ROOT/.ppu-test-source-commit")" != "$PPU_UPSTREAM_COMMIT" ]]; then
            echo "[test-source] Existing source tree does not match this artifact: $PPU_SOURCE_ROOT" >&2
            exit 1
        fi
    else
        mkdir -p "$PPU_SOURCE_ROOT"
        tar -xzf "$WHEEL_DIR/ppu-test-source.tar.gz" -C "$PPU_SOURCE_ROOT"
        test -f "$PPU_SOURCE_ROOT/test/run_test.py"
        test -f "$PPU_SOURCE_ROOT/.ci/docker/requirements-ci.txt"
        printf '%s\n' "$PPU_UPSTREAM_COMMIT" > "$PPU_SOURCE_ROOT/.ppu-test-source-commit"
    fi
    mkdir -p "$PPU_SOURCE_ROOT/.ci/ppu"
    # Copy scripts only; do not duplicate wheels or source archives inside the source tree.
    cp "$PPU_CI_DIR"/*.sh "$PPU_CI_DIR"/*.py "$PPU_SOURCE_ROOT/.ci/ppu/"
else
    PPU_SOURCE_ROOT="$PPU_DEPLOY_ROOT"
fi
export REPO_ROOT="$PPU_SOURCE_ROOT"
export PIP_BREAK_SYSTEM_PACKAGES=1
cd "$REPO_ROOT"
echo "[test-source] Source dir: $REPO_ROOT upstream=${PPU_UPSTREAM_COMMIT:-unknown}"
