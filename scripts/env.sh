#!/usr/bin/env bash
# Source once in a child process. Do not mutate the caller's environment.
set -eo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
: "${DPA4_PYTHON:=python3}"
: "${DPA4_CANN_ENV:=/usr/local/Ascend/ascend-toolkit/set_env.sh}"
: "${DPA4_OUTPUT_ROOT:=$REPO/runs}"
: "${DPA4_CACHE_ROOT:=$REPO/.cache}"
: "${DPA4_DEEPMD_ROOT:?Set DPA4_DEEPMD_ROOT to the directory containing deepmd}"
: "${DPA4_FLAGGEMS_ROOT:?Set DPA4_FLAGGEMS_ROOT to the FlagGems checkout}"
: "${DPA4_DATA_ROOT:?Set DPA4_DATA_ROOT to the local training inputs directory}"
[[ -r "$DPA4_CANN_ENV" ]] || { echo "Cannot read CANN environment at $DPA4_CANN_ENV" >&2; exit 2; }
# shellcheck disable=SC1090
source "$DPA4_CANN_ENV"
set -u
unset CV8_PROBE PYTHONOPTIMIZE
export DPA4_OUTPUT_ROOT DPA4_CACHE_ROOT DPA4_DATA_ROOT DPA4_DEEPMD_ROOT DPA4_FLAGGEMS_ROOT
mkdir -p "$DPA4_OUTPUT_ROOT" "$DPA4_CACHE_ROOT"
export DEVICE=cpu DP_BACKEND=pytorch DP_INTERFACE_PREC=high DP_JIT=0
export DP_COMPILE_INFER=0 DP_TF32_INFER=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUM_WORKERS=0
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 USE_C_EXTENSION=0 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$DPA4_CACHE_ROOT" PYTHONPYCACHEPREFIX="$DPA4_CACHE_ROOT/pycache"
export TRITON_CACHE_DIR="$DPA4_CACHE_ROOT/triton" FLAGGEMS_CACHE_DIR="$DPA4_CACHE_ROOT/flaggems"
export PYTHONPATH="$REPO/src/common:$REPO/src/model:$REPO/src/training:$REPO/src/kernels:$REPO/src/optimizer:$DPA4_DEEPMD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export DPA4_LOAD=large DPA4_GLOBAL_BATCH=4864 DPA4_ZH_LOAD=large DPA4_PARTS=1
export DPA4_GEMS_INCLUDE="mul,mul_,add,add_,sigmoid,tanh" DPA4_GEMS_RECORD=1 DPA4_GEMS_SCOPE=activation
export DPA4_OP_AUDIT=1 DPA4_DIAGNOSTIC_MODE=profile DPA4_C4_TRAIN_IMPL=scripted DPA4_JIT_OPTIMIZE=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export DPA4_BRANCH="12_13_14_F1_F4_F5_F6_B1_B2_B3_B4_B5_B6"
cd "$REPO"
