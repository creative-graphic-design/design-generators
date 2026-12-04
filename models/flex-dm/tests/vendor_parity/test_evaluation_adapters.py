import json
import sys
from pathlib import Path
from types import SimpleNamespace

from vendor_parity import evaluation_adapters as adapters


def test_adapter_cli_output_and_elem_group(tmp_path, monkeypatch) -> None:
    weights = tmp_path / "weights"
    (weights / "package").mkdir(parents=True)
    output = tmp_path / "result.json"
    calls = []
    batch = {"task": "elem", "batch": 0, "outputs": {"left": [[60]]}, "lengths": [0]}

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "flex-dm-evaluate":
            Path(command[-1]).write_text(json.dumps([batch]))
        return SimpleNamespace(stdout='{"elem":{"left":1.0}}')

    monkeypatch.setattr(adapters.subprocess, "run", run)
    common = [
        f"--weights={weights}",
        f"--inputs={tmp_path}",
        '--settings={"dataset_name":"crello","task_mode":"elem","seed":0}',
        f"--output={output}",
    ]
    monkeypatch.setattr(sys, "argv", ["package_evaluation_adapter.py", *common])
    adapters.package_main()
    assert calls[0][0] == "flex-dm-evaluate" and "--seed" not in calls[0]
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["predictions"][0]["predictions"]["left"] == [60]
    assert result["metrics"] == {"elem": {"left": 1.0}}
    assert adapters._reference_group(None) == ("elem", None)

    monkeypatch.setattr(sys, "argv", ["original_evaluation_adapter.py", *common])
    sys.argv.extend(("--reference-python", "/existing/tensorflow/bin/python"))
    adapters.original_main()
    assert calls[1][0] == "/existing/tensorflow/bin/python"
