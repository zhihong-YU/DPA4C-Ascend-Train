#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
if [[ $# -gt 1 ]]; then echo "Expected at most one run ID" >&2; exit 2; fi
tag="${1:-train-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
bash "$here/train.sh" "$tag"
exec bash "$here/validate.sh" "$tag"
