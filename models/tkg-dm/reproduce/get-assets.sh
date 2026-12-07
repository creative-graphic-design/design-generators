#!/usr/bin/env bash
# @file models/tkg-dm/reproduce/get-assets.sh
# @brief Check out the pinned TKG-DM author reference.
# @description
#   TKG_DM_AUTHOR_REPO and TKG_DM_PARITY_OUTPUT_DIR override the repository-root-relative
#   defaults .cache/tkg-dm/author and .cache/tkg-dm/parity-output, respectively.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Check out the pinned author source without redistributing it.
# @noargs
# @option --help Display usage without creating the source checkout.
# @example
#   bash models/tkg-dm/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf 'usage: bash models/tkg-dm/reproduce/get-assets.sh\n'
    printf '  TKG_DM_AUTHOR_REPO default: .cache/tkg-dm/author\n'
    printf '  TKG_DM_PARITY_OUTPUT_DIR default: .cache/tkg-dm/parity-output\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This step takes no arguments.\n' >&2
    return 2
  fi

  local author_repo="${TKG_DM_AUTHOR_REPO:-.cache/tkg-dm/author}"
  local parity_output_dir="${TKG_DM_PARITY_OUTPUT_DIR:-.cache/tkg-dm/parity-output}"

  mkdir -p "$(dirname -- "$author_repo")"
  git clone https://github.com/ryugo417/TKG-DM.git "$author_repo"
  git -C "$author_repo" checkout 6dae8837021e4dd2eeea8e53b9ca7c5c8447bd10
  mkdir -p "$parity_output_dir"
}

main "$@"
