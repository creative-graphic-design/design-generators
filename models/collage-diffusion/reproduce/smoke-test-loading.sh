#!/usr/bin/env bash
# @file models/collage-diffusion/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the pinned Collage Diffusion base checkpoint.
# @description
#   Loads the pinned mirror with the scheduler required by attention guidance.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the base checkpoint and report the pipeline type.
# @noargs
# @example
#   bash models/collage-diffusion/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  uv run --package collage-diffusion python -c '
from diffusers import EulerAncestralDiscreteScheduler
from collage_diffusion import CollageDiffusionPipeline

base = "sd2-community/stable-diffusion-2-1-base"
revision = "4e63672c03103b6c636b8fb4119ba982469b2955"
scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
    base, subfolder="scheduler", revision=revision
)
pipe = CollageDiffusionPipeline.from_pretrained(
    base, revision=revision, scheduler=scheduler
)
print(type(pipe).__name__)
'
}

main "$@"
