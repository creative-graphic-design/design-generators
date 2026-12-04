#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/convert-checkpoints.sh
# @brief Convert both LayoutDiffusion checkpoints.
# @description
#   Converts the documented RICO25 and PubLayNet EMA checkpoints to local pipelines.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the existing EMA checkpoints for both datasets.
# @noargs
# @option --help Display usage without loading or converting checkpoints.
# @example
#   bash models/layout-diffusion/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package layout-diffusion \
    models/layout-diffusion/scripts/convert_original_checkpoint.py \
    --dataset rico25 \
    --checkpoint-dir .cache/layout-diffusion/original/results/checkpoint/discrete_gaussian_pow2.5_aux_lex_ltrb_200_fine_4e5 \
    --checkpoint-name ema_0.9999_175000.pt \
    --output-dir .cache/layout-diffusion/converted/layout-diffusion-rico25
  uv run --locked --package layout-diffusion \
    models/layout-diffusion/scripts/convert_original_checkpoint.py \
    --dataset publaynet \
    --checkpoint-dir .cache/layout-diffusion/original/results/checkpoint/gaussian_refine_pow2.5_aux_lex_ltrb_200_5e5_pub \
    --checkpoint-name ema_0.9999_400000.pt \
    --output-dir .cache/layout-diffusion/converted/layout-diffusion-publaynet
}

main "$@"
