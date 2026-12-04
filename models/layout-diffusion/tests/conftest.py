import os
from pathlib import Path

import pytest


@pytest.fixture
def fake_commands(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "commands.jsonl"
    recorder = (
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "entry = {'name': Path(sys.argv[0]).name, 'cwd': os.getcwd(), "
        "'argv': sys.argv[1:], 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}\n"
        "with Path(os.environ['REPRODUCE_RECORD']).open('a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps(entry) + '\\n')\n"
    )
    for name in ("git", "uv"):
        executable = bin_dir / name
        executable.write_text(recorder, encoding="utf-8")
        executable.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["REPRODUCE_RECORD"] = str(record)
    return env, record
