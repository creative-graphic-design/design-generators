import json
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[3]
REPRODUCE = REPO_ROOT / "models" / "layout-diffusion" / "reproduce"

Command = tuple[str, list[str], str]
ScriptCase = tuple[str, list[str], list[Command]]


def assert_commands_forwarded(
    tmp_path: Path,
    fake_commands: tuple[dict[str, str], Path],
    cases: tuple[ScriptCase, ...],
) -> None:
    env, record = fake_commands
    expected = []
    for script_name, args, commands in cases:
        run_env = env.copy()
        run_env["CUDA_VISIBLE_DEVICES"] = commands[0][2]
        result = subprocess.run(
            ["bash", str(REPRODUCE / script_name), *args],
            cwd=tmp_path,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        expected.extend(
            {"name": name, "cwd": str(REPO_ROOT), "argv": argv, "cuda": cuda}
            for name, argv, cuda in commands
        )

    actual = [
        json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()
    ]
    assert actual == expected
