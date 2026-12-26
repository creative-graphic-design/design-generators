from __future__ import annotations

import re
from pathlib import Path


def test_reproducibility_code_fences_are_tagged():
    model_dir = Path(__file__).resolve().parents[1]
    readme = (model_dir / "README.md").read_text(encoding="utf-8")
    reproducing = (model_dir / "REPRODUCING.md").read_text(encoding="utf-8")
    assert "models/layout-dm/REPRODUCING.md" in readme

    fence_lines = [line for line in reproducing.splitlines() if line.startswith("```")]

    assert len(fence_lines) % 2 == 0
    opening_fences = fence_lines[::2]
    closing_fences = fence_lines[1::2]

    assert all(fence in {"```bash", "```text"} for fence in opening_fences)
    assert all(fence == "```" for fence in closing_fences)
    assert opening_fences.count("```text") == 2

    bash_blocks = [
        " ".join(block.split())
        for block in re.findall(r"```bash\n(.*?)\n```", reproducing, re.DOTALL)
    ]
    assert bash_blocks == [
        "bash models/layout-dm/reproduce/get-assets.sh",
        'bash models/layout-dm/reproduce/generate-references.sh "$GPU_ID"',
        "bash models/layout-dm/reproduce/convert-checkpoints.sh",
        "bash models/layout-dm/reproduce/smoke-test-loading.sh",
        'bash models/layout-dm/reproduce/run-parity-checks.sh "$GPU_ID"',
    ]

    wrapper_commands = {
        "get-assets.sh": [
            "git submodule update --init vendor/layout-dm",
            "uv run --package layout-dm models/layout-dm/scripts/download_original.py --output-dir .cache/layout-dm/original",
        ],
        "generate-references.sh": [
            "uv run --package layout-dm --extra vendor models/layout-dm/scripts/generate_reference_outputs.py --dataset rico25 --starter-dir .cache/layout-dm/original/download --output-dir models/layout-dm/tests/vendor_parity/fixtures/rico25 --sampling deterministic --seed 0 --batch-size 1",
            "uv run --package layout-dm --extra vendor models/layout-dm/scripts/generate_reference_outputs.py --dataset publaynet --starter-dir .cache/layout-dm/original/download --output-dir models/layout-dm/tests/vendor_parity/fixtures/publaynet --sampling deterministic --seed 0 --batch-size 1",
        ],
        "convert-checkpoints.sh": [
            "uv run --package layout-dm --extra convert models/layout-dm/scripts/convert_original_checkpoint.py --dataset rico25 --starter-dir .cache/layout-dm/original/download --output-dir .cache/layout-dm/converted/layoutdm-rico25",
            "uv run --package layout-dm --extra convert models/layout-dm/scripts/convert_original_checkpoint.py --dataset publaynet --starter-dir .cache/layout-dm/original/download --output-dir .cache/layout-dm/converted/layoutdm-publaynet",
        ],
        "smoke-test-loading.sh": [
            "uv run --package layout-dm models/layout-dm/scripts/smoke_from_pretrained.py --path .cache/layout-dm/converted/layoutdm-rico25 --path .cache/layout-dm/converted/layoutdm-publaynet",
        ],
        "run-parity-checks.sh": [
            "uv run --package layout-dm --with pytest pytest models/layout-dm/tests/vendor_parity -m vendor_parity -rs",
        ],
    }
    for script_name, expected_commands in wrapper_commands.items():
        script = (model_dir / "reproduce" / script_name).read_text(encoding="utf-8")
        normalized_script = script.replace("\\\n", " ")
        commands = [
            " ".join(line.split())
            for line in normalized_script.splitlines()
            if line.strip().startswith(("git submodule update ", "uv run "))
        ]
        assert commands == expected_commands
