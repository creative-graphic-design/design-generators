import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from vendor_parity import evaluation_adapters as adapters


@pytest.mark.vendor_parity
def test_original_vendor_import_path_loads_mfp() -> None:
    pytest.importorskip("tensorflow")
    vendor = Path(__file__).resolve().parents[4] / "vendor" / "flex-dm"
    import_paths = adapters._original_import_paths(vendor)
    completed = subprocess.run(
        [sys.executable, "-c", "from mfp.models.mfp import MFP"],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ
        | {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": os.pathsep.join(import_paths),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    assert completed.returncode == 0, completed.stderr


def test_adapter_cli_output_and_elem_group(tmp_path, monkeypatch) -> None:
    weights = tmp_path / "weights"
    (weights / "package").mkdir(parents=True)
    output = tmp_path / "result.json"
    calls = []
    batch = {"task": "elem", "batch": 0, "outputs": {"left": [[60]]}, "lengths": [0]}

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "flex-dm-evaluate":
            prediction_path = command[command.index("--prediction-output") + 1]
            tf32_path = command[command.index("--tf32-record-output") + 1]
            Path(prediction_path).write_text(json.dumps([batch]))
            Path(tf32_path).write_text(
                '{"matmul_allow_tf32":false,"cudnn_allow_tf32":false}'
            )
        return SimpleNamespace(returncode=0, stderr="", stdout='{"elem":{"left":1.0}}')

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
    assert result["tf32_settings"] == {
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    assert adapters._reference_group(None) == ("elem", None)

    monkeypatch.setattr(sys, "argv", ["original_evaluation_adapter.py", *common])
    sys.argv.extend(("--reference-python", "/existing/tensorflow/bin/python"))
    adapters.original_main()
    assert calls[1][0] == "/existing/tensorflow/bin/python"


def test_package_adapter_reads_and_writes_tagged_undefined_metric(
    tmp_path, monkeypatch
) -> None:
    weights = tmp_path / "weights"
    (weights / "package").mkdir(parents=True)
    output = tmp_path / "result.json"

    def run(command, **kwargs):
        if command[0] == "flex-dm-evaluate":
            prediction_path = command[command.index("--prediction-output") + 1]
            tf32_path = command[command.index("--tf32-record-output") + 1]
            Path(prediction_path).write_text("[]")
            Path(tf32_path).write_text(
                '{"matmul_allow_tf32":false,"cudnn_allow_tf32":false}'
            )

        return SimpleNamespace(
            returncode=0,
            stderr="",
            stdout='{"elem":{"left":{"$flex_dm_float":"nan"}}}',
        )

    monkeypatch.setattr(adapters.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package_evaluation_adapter.py",
            f"--weights={weights}",
            f"--inputs={tmp_path}",
            '--settings={"dataset_name":"crello","task_mode":"elem","seed":0}',
            f"--output={output}",
        ],
    )

    adapters.package_main()

    result = json.loads(output.read_text(encoding="utf-8"))
    assert math.isnan(adapters.decode_metric_json(result["metrics"])["elem"]["left"])
    assert result["metrics"] == {"elem": {"left": {"$flex_dm_float": "nan"}}}


def test_adapter_result_json_rejects_non_finite_prediction_field(tmp_path) -> None:
    result = adapters._build_result(
        [{"task": "elem", "predictions": {"left": [math.nan]}}],
        {"elem": {"left": math.nan}},
    )

    with pytest.raises(
        ValueError, match=r"predictions\[0\].predictions.left\[0\].*finite"
    ):
        adapters._write_result(tmp_path / "result.json", result)


def test_package_adapter_includes_child_stderr_on_failure(
    tmp_path, monkeypatch
) -> None:
    weights = tmp_path / "weights"
    (weights / "package").mkdir(parents=True)
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        adapters.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stderr="Traceback: vector field mask mismatch", stdout=""
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package_evaluation_adapter.py",
            f"--weights={weights}",
            f"--inputs={tmp_path}",
            '--settings={"dataset_name":"crello","task_mode":"elem","seed":0}',
            f"--output={output}",
        ],
    )

    with pytest.raises(RuntimeError, match="Traceback: vector field mask mismatch"):
        adapters.package_main()


@pytest.mark.vendor_parity
def test_original_worker_uses_nested_downloaded_dataset(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    class StopWorker(Exception):
        pass

    class EvaluationLoader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            def main() -> None:
                job_dir = Path(sys.argv[sys.argv.index("--job-dir") + 1])
                run_args = json.loads((job_dir / "args.json").read_text())
                resolved_data_dirs.append(Path(run_args["data_dir"]))
                raise StopWorker

            module.main = main
            module.evaluate = lambda *args: {}

    asset_root = tmp_path / "assets"
    data_dir = asset_root / "data" / "crello" / "crello"
    data_dir.mkdir(parents=True)
    for filename in ("count.json", "vocabulary.json", "test-000.tfrecord"):
        (data_dir / filename).touch()
    original_dir = tmp_path / "weights" / "original"
    (original_dir / "checkpoints").mkdir(parents=True)
    (original_dir / "args.json").write_text('{"dataset_name":"crello"}')
    output = tmp_path / "output.json"
    resolved_data_dirs = []

    mfp = ModuleType("mfp")
    mfp.__path__ = []
    mfp_models = ModuleType("mfp.models")
    mfp_models.__path__ = []
    mfp_model = ModuleType("mfp.models.mfp")

    class MFP:
        @staticmethod
        def call(*args, **kwargs):
            return {}

    mfp_model.MFP = MFP
    monkeypatch.setitem(sys.modules, "mfp", mfp)
    monkeypatch.setitem(sys.modules, "mfp.models", mfp_models)
    monkeypatch.setitem(sys.modules, "mfp.models.mfp", mfp_model)

    class Experimental:
        enabled = True

        @classmethod
        def enable_tensor_float_32_execution(cls, enabled: bool) -> None:
            cls.enabled = enabled

        @classmethod
        def tensor_float_32_execution_enabled(cls) -> bool:
            return cls.enabled

    tensorflow = ModuleType("tensorflow")
    tensorflow.config = SimpleNamespace(experimental=Experimental)
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    monkeypatch.setattr(
        importlib.util,
        "spec_from_file_location",
        lambda name, path: importlib.util.spec_from_loader(name, EvaluationLoader()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "original_evaluation_adapter.py",
            "--weights",
            str(tmp_path / "weights"),
            "--inputs",
            str(asset_root),
            "--settings",
            '{"dataset_name":"crello","task_mode":"elem","seed":0}',
            "--output",
            str(output),
        ],
    )

    with pytest.raises(StopWorker):
        adapters._original_worker_main()

    assert resolved_data_dirs == [data_dir]
