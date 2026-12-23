#!/usr/bin/env bash
set -euo pipefail

PPU_CI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPU_DEPLOY_ROOT="$(cd "$PPU_CI_DIR/../.." && pwd)"
if [[ -f "$PPU_DEPLOY_ROOT/scripts/setup.sh" ]]; then
    export WHEEL_DIR="${WHEEL_DIR:-$PPU_CI_DIR/wheelhouse}"
    WHEEL_DIR="$(cd "$WHEEL_DIR" && pwd)"
    PPU_SOURCE_ROOT="$PPU_DEPLOY_ROOT/pytorch"
    if [[ ! -e "$PPU_SOURCE_ROOT" && -f "$WHEEL_DIR/ppu-test-source.tar.gz" ]]; then
        mkdir -p "$PPU_SOURCE_ROOT"
        tar -xzf "$WHEEL_DIR/ppu-test-source.tar.gz" -C "$PPU_SOURCE_ROOT"
    fi
    for required in test/run_test.py .ci/docker/requirements-ci.txt; do
        if [[ ! -f "$PPU_SOURCE_ROOT/$required" ]]; then
            echo "[test-source] 测试源码未准备完整，缺少：$PPU_SOURCE_ROOT/$required" >&2
            exit 1
        fi
    done
    mkdir -p "$PPU_SOURCE_ROOT/.ci/ppu"
    cp "$PPU_CI_DIR"/*.sh "$PPU_CI_DIR"/*.py "$PPU_SOURCE_ROOT/.ci/ppu/"
else
    PPU_SOURCE_ROOT="$PPU_DEPLOY_ROOT"
fi
export REPO_ROOT="$PPU_SOURCE_ROOT"
export PIP_BREAK_SYSTEM_PACKAGES=1
cd "$REPO_ROOT"
echo "[test-source] Source dir: $REPO_ROOT"
