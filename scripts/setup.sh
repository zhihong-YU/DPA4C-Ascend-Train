#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
source "$here/env.sh"
exec "$DPA4_PYTHON" "$here/preflight.py" "$@"
