from pathlib import Path


REPRODUCE_SCRIPT = (
    Path(__file__).resolve().parents[1] / "reproduce" / "run-parity-checks.sh"
)


def test_parity_script_selects_released_checkpoint_checks() -> None:
    script = REPRODUCE_SCRIPT.read_text(encoding="utf-8")
    pytest_commands = [
        line.strip() for line in script.splitlines() if "pytest " in line
    ]

    assert len(pytest_commands) == 1
    assert pytest_commands[0].endswith(
        "pytest models/flex-dm/tests/vendor_parity/test_flex_dm_parity.py "
        "-m vendor_parity"
    )
