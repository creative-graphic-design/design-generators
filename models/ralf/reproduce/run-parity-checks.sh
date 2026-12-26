#!/usr/bin/env bash
# @file models/ralf/reproduce/run-parity-checks.sh
# @brief Run RALF fixture and full TEST parity checks for one condition.
# @description
#   Uses the frozen evaluator runtime and preserves condition-specific seeds
#   and cuDNN settings for the selected dataset-condition pair.

set -Eeuo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd -- "$repo_root"

# @description Compare the package and original evaluator for one matrix row.
# @arg $1 GPU_ID CUDA device index for the parity run.
# @arg $2 DATA_ROOT Directory containing the cgl/ or pku/ TEST data.
# @arg $3 EVALUATOR_PYTHON Executable from the frozen cu128 evaluator runtime.
# @arg $4 DATASET Dataset name: cgl or pku.
# @arg $5 CONDITION Condition name from the RALF parity matrix.
# @arg $6 CAMPAIGN_ROOT S5 campaign root for this dataset-condition pair.
# @arg $7 OUTPUT_ROOT New scratch root for parity artifacts.
# @arg $8 RUNTIME_FREEZE_PATH Recorded freeze for the evaluator runtime.
# @arg $9 VENDOR_JOB Original CGL unconditional vendor job directory, when needed.
# @option --help Show usage without running tests or inference.
# @example
#   bash models/ralf/reproduce/run-parity-checks.sh "$GPU_ID" "$DATA_ROOT" "$EVALUATOR_PYTHON" cgl unconditional "$CAMPAIGN_ROOT" "$OUTPUT_ROOT" "$RUNTIME_FREEZE_PATH" "$VENDOR_JOB"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s' 'Usage: bash models/ralf/reproduce/run-parity-checks.sh GPU_ID DATA_ROOT EVALUATOR_PYTHON DATASET CONDITION CAMPAIGN_ROOT OUTPUT_ROOT RUNTIME_FREEZE_PATH [VENDOR_JOB]
GPU_ID is one numeric device; paths resolve from the repository root. Inputs are TEST data, frozen cu128 Python, S5 campaign, and runtime freeze; OUTPUT_ROOT is new.
DATASET is cgl/pku; CONDITION is unconditional, label, label-size, completion, refinement, or relation. CGL unconditional needs VENDOR_JOB.
Run each dataset-condition row. Relation uses seeds 0, 1, and 2; other conditions use inference seeds 0, 1, and 2 with cuDNN disabled.
'
    return 0
  fi
  if [[ $# -lt 8 || $# -gt 9 || -z "$1" || "$1" == *,* || ! "$1" =~ ^[0-9]+$ ]]; then
    printf 'Supply GPU_ID, DATA_ROOT, EVALUATOR_PYTHON, DATASET, CONDITION, CAMPAIGN_ROOT, OUTPUT_ROOT, RUNTIME_FREEZE_PATH, and optional VENDOR_JOB.\n' >&2
    return 2
  fi

  local gpu_id="$1" data_root="$2" evaluator_python="$3"
  local dataset="$4" condition="$5" campaign_root="$6" output_root="$7"
  local runtime_freeze_path="$8" vendor_job="${9:-}"
  local runner=models/ralf/tests/vendor_parity/run_condition_parity.py
  local seed condition_args=() vendor_args=()

  if [[ -z "$output_root" || ! -d "$data_root" || ! -x "$evaluator_python" || ! -d "$campaign_root" || ! -f "$runtime_freeze_path" ]]; then
    printf 'DATA_ROOT, EVALUATOR_PYTHON, CAMPAIGN_ROOT, and RUNTIME_FREEZE_PATH must name existing inputs.\n' >&2
    return 2
  fi
  if [[ "$dataset" != cgl && "$dataset" != pku ]]; then
    printf 'DATASET must be cgl or pku.\n' >&2
    return 2
  fi
  case "$condition" in
    unconditional|label|label-size|completion|refinement|relation) ;;
    *) printf 'CONDITION must be unconditional, label, label-size, completion, refinement, or relation.\n' >&2; return 2 ;;
  esac
  if [[ "$dataset" == cgl && "$condition" == unconditional ]]; then
    if [[ $# -ne 9 || -z "$vendor_job" || ! -d "$vendor_job" ]]; then
      printf 'CGL unconditional parity requires an existing VENDOR_JOB directory.\n' >&2
      return 2
    fi
    vendor_args=(--vendor-job-path "$vendor_job")
  elif [[ $# -ne 8 ]]; then
    printf 'VENDOR_JOB is only accepted for CGL unconditional parity.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$gpu_id"
  uv run --package ralf --extra vendor --with pytest pytest models/ralf/tests/vendor_parity -m vendor_parity -q

  if [[ "$condition" == relation ]]; then
    for seed in 0 1 2; do
      condition_args=(--seed "$seed")
      run_condition "$seed"
    done
  else
    condition_args=(--disable-cudnn)
    run_condition
  fi
}

run_condition() {
  local seed="${1:-}" condition_output="$output_root/$dataset/$condition"
  if [[ "$condition" == relation ]]; then
    condition_output="$condition_output/seed-$seed"
  fi
  "$evaluator_python" "$runner" \
    --dataset-root "$data_root" \
    --dataset "$dataset" \
    --condition "$condition" \
    --campaign-root "$campaign_root" \
    --output-root "$condition_output" \
    --runtime-freeze-path "$runtime_freeze_path" \
    --gpu "$gpu_id" \
    ${vendor_args[@]+"${vendor_args[@]}"} \
    "${condition_args[@]}"
}

main "$@"
