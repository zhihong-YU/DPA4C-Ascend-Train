#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
source "$here/env.sh"
if [[ $# -ne 1 ]]; then echo "Usage: profile.sh RUN_ID" >&2; exit 2; fi
[[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$ ]] || exit 2
exec "$DPA4_PYTHON" "$here/audit.py" "$DPA4_OUTPUT_ROOT/$1"
