#!/usr/bin/env bash
# @file models/structure-diffusion/reproduce/run-parity-checks.sh
# @brief Run StructureDiffusion's coupled CPU reference comparisons.
# @description Run the 64-pixel rehearsal and start the 512-pixel comparison only if its projected runtime fits the session cap.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare package behavior and images with the pinned reference.
# @noargs
# @option --help Display usage without loading the reference model.
# @example
#   bash models/structure-diffusion/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/structure-diffusion/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  UV_NO_SYNC=1 PYTHONPATH=vendor/structured-diffusion-guidance \
    PARITY_REQUIRE=1 SDG_COMPARE_RESOLUTION=64 \
    uv run --package structure-diffusion --with pytest pytest \
      models/structure-diffusion/tests/vendor_parity/test_cpu_image_parity.py \
      -m vendor_parity -vv -s

  local report_dir="${STRUCTURE_DIFFUSION_PARITY_OUTPUT:-.cache/structure_diffusion/parity}"
  local report_path="$report_dir/cpu-64.json"
  python3 - "$report_path" <<'PY'
import json
import math
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
try:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    raw_elapsed_seconds = report["elapsed_seconds"]
    if isinstance(raw_elapsed_seconds, bool) or not isinstance(
        raw_elapsed_seconds, (int, float)
    ):
        raise TypeError("elapsed_seconds must be a JSON number")
    rehearsal_seconds = float(raw_elapsed_seconds)
except (
    OSError,
    KeyError,
    TypeError,
    ValueError,
    OverflowError,
    json.JSONDecodeError,
) as error:
    print(
        f"Cannot read a valid elapsed_seconds value from {report_path}; "
        "refusing to start the 512x512 comparison.",
        file=sys.stderr,
    )
    raise SystemExit(2) from error

if not math.isfinite(rehearsal_seconds) or rehearsal_seconds <= 0:
    print(
        f"Invalid 64x64 rehearsal elapsed_seconds in {report_path}; "
        "refusing to start the 512x512 comparison.",
        file=sys.stderr,
    )
    raise SystemExit(2)

projected_seconds = rehearsal_seconds * (948.902 / 126.777)
session_cap_seconds = 6.25 * 60 * 60
if projected_seconds > session_cap_seconds:
    print(
        f"Stopping before 512x512: projected runtime {projected_seconds:.1f} "
        f"seconds exceeds the 0.5 CU cap ({session_cap_seconds:.0f} seconds).",
        file=sys.stderr,
    )
    raise SystemExit(1)

print(
    f"Projected 512x512 runtime {projected_seconds:.1f} seconds is within "
    f"the 0.5 CU cap ({session_cap_seconds:.0f} seconds)."
)
PY

  UV_NO_SYNC=1 PYTHONPATH=vendor/structured-diffusion-guidance \
    PARITY_REQUIRE=1 SDG_COMPARE_RESOLUTION=512 \
    uv run --package structure-diffusion --with pytest pytest \
      models/structure-diffusion/tests/vendor_parity/test_cpu_image_parity.py \
      -m vendor_parity -vv -s
}

main "$@"
