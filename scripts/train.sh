#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
source "$here/env.sh"
if [[ $# -gt 1 ]]; then echo "Expected at most one run ID" >&2; exit 2; fi
tag="${1:-train-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
"$DPA4_PYTHON" "$here/preflight.py"
exec "$DPA4_PYTHON" "$REPO/src/training/train.py" --tag "$tag"
