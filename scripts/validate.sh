#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
source "$here/env.sh"
if (( $# < 1 || $# > 2 )); then echo "Usage: validate.sh RUN_ID [CONTROL_ID]" >&2; exit 2; fi
for id in "$@"; do [[ "$id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$ ]] || exit 2; done
run="$DPA4_OUTPUT_ROOT/$1"
"$DPA4_PYTHON" "$here/preflight.py"
"$DPA4_PYTHON" "$here/check_cpu.py" "$run"
"$DPA4_PYTHON" "$here/audit.py" "$run"
exec "$DPA4_PYTHON" "$here/validate.py" "$@"
