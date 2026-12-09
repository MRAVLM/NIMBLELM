#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../rust/nimblelm-core"
if ! command -v maturin >/dev/null 2>&1; then
  echo "maturin not found. pip install maturin" >&2
  exit 1
fi
maturin build --release
pip install --force-reinstall target/wheels/*.whl