from pathlib import Path
import subprocess

import pytest

from reproduce_test_helpers import REPRODUCE, assert_commands_forwarded


SCRIPT_NAMES = (
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)


@pytest.mark.parametrize("script_name", SCRIPT_NAMES)
def test_reproduce_script_help_does_not_call_external_commands(
    tmp_path: Path, fake_commands: tuple[dict[str, str], Path], script_name: str
) -> None:
    env, record = fake_commands
    result = subprocess.run(
        ["bash", str(REPRODUCE / script_name), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert not record.exists()


def test_reproduce_scripts_forward_existing_commands_to_fakes(
    tmp_path: Path, fake_commands: tuple[dict[str, str], Path]
) -> None:
    cases = (
        (
            "generate-references.sh",
            [],
            [
                (
                    "uv",
                    [
                        "run",
                        "--locked",
                        "--package",
                        "layout-diffusion",
                        "--extra",
                        "vendor",
                        "--with",
                        "spacy",
                        "--with",
                        "pyyaml",
                        "--with",
                        "sacremoses",
                        "models/layout-diffusion/scripts/generate_reference_outputs.py",
                        "--dataset",
                        "all",
                        "--seed",
                        "101",
                    ],
                    "2",
                ),
            ],
        ),
        (
            "convert-checkpoints.sh",
            [],
            [
                (
                    "uv",
                    [
                        "run",
                        "--locked",
                        "--package",
                        "layout-diffusion",
                        "models/layout-diffusion/scripts/convert_original_checkpoint.py",
                        "--dataset",
                        "rico25",
                        "--checkpoint-dir",
                        ".cache/layout-diffusion/original/results/checkpoint/discrete_gaussian_pow2.5_aux_lex_ltrb_200_fine_4e5",
                        "--checkpoint-name",
                        "ema_0.9999_175000.pt",
                        "--output-dir",
                        ".cache/layout-diffusion/converted/layout-diffusion-rico25",
                    ],
                    "",
                ),
                (
                    "uv",
                    [
                        "run",
                        "--locked",
                        "--package",
                        "layout-diffusion",
                        "models/layout-diffusion/scripts/convert_original_checkpoint.py",
                        "--dataset",
                        "publaynet",
                        "--checkpoint-dir",
                        ".cache/layout-diffusion/original/results/checkpoint/gaussian_refine_pow2.5_aux_lex_ltrb_200_5e5_pub",
                        "--checkpoint-name",
                        "ema_0.9999_400000.pt",
                        "--output-dir",
                        ".cache/layout-diffusion/converted/layout-diffusion-publaynet",
                    ],
                    "",
                ),
            ],
        ),
        (
            "smoke-test-loading.sh",
            [],
            [
                (
                    "uv",
                    [
                        "run",
                        "--locked",
                        "--package",
                        "layout-diffusion",
                        "models/layout-diffusion/scripts/smoke_from_pretrained.py",
                        "--path",
                        ".cache/layout-diffusion/converted/layout-diffusion-rico25",
                        "--path",
                        ".cache/layout-diffusion/converted/layout-diffusion-publaynet",
                    ],
                    "",
                ),
            ],
        ),
        (
            "run-parity-checks.sh",
            [],
            [
                (
                    "uv",
                    [
                        "run",
                        "--locked",
                        "--package",
                        "layout-diffusion",
                        "pytest",
                        "models/layout-diffusion/tests",
                        "-m",
                        "vendor_parity",
                    ],
                    "2",
                ),
            ],
        ),
    )

    assert_commands_forwarded(tmp_path, fake_commands, cases)
