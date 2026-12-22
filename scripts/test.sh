#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
repo="$(cd -- "$here/.." && pwd -P)"
unset DPA4_TEST_NPU
if (( $# > 0 )); then
    if (( $# != 1 )) || [[ "$1" != "--device" ]]; then
        echo "Usage: scripts/test.sh [--device]" >&2
        exit 2
    fi
    source "$here/env.sh"
    "$DPA4_PYTHON" "$here/preflight.py" --device
    export DPA4_TEST_NPU=1
fi
exec "${DPA4_PYTHON:-python3}" -B -m unittest discover -s "$repo/tests" -v
