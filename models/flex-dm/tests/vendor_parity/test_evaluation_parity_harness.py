import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vendor_parity.run_evaluation_parity import (
    _compare_metrics,
    _compare_predictions,
    _continuous_metric_bounds,
    _prediction_difference_distribution,
    _run_adapter,
    _validate_system,
    build_artifact,
    sha256_path,
)
from vendor_parity.evaluation_adapters import _configure_tensorflow_tf32
from flex_dm.evaluation import _configure_tf32_for_evaluation
from flex_dm.evaluation import decode_metric_json, encode_metric_json


def _record(
    task: str, predictions: dict[str, object], row: int = 0
) -> dict[str, object]:
    return {"task": task, "batch": 0, "row": row, "predictions": predictions}


def test_directory_hash_preserves_file_boundaries(tmp_path: Path) -> None:
    packed, split = tmp_path / "packed", tmp_path / "split"
    packed.mkdir()
    split.mkdir()
    (packed / "a").write_bytes(b"xb\0y")
    (split / "a").write_bytes(b"x")
    (split / "b").write_bytes(b"y")
    assert sha256_path(packed) != sha256_path(split)


def test_artifact_records_hashes_commits_predictions_and_metric_verdicts(
    tmp_path: Path,
) -> None:
    weights, inputs = (tmp_path / name for name in ("weights.bin", "inputs.json"))
    weights.write_bytes(b"weights")
    inputs.write_bytes(b"inputs")
    package = {
        "predictions": [_record("pos", {"left": [1.0]})],
        "prediction_count": 1,
        "out_of_bounds_count": 0,
        "prediction_frame": "original_input",
        "tf32_settings": {
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
        },
        "metrics": {"pos": {"left": 0.5}},
    }
    original = {
        **package,
        "tf32_settings": {"tensor_float_32_execution_enabled": False},
    }
    artifact = build_artifact(
        weights,
        inputs,
        {"dataset_name": "rico", "task_mode": "all_feat", "seed": 0},
        "package-commit",
        "original-commit",
        package,
        original,
    )

    assert artifact["sha256"] == {
        "weights": sha256_path(weights),
        "inputs": sha256_path(inputs),
        "package_predictions": sha256_path(
            tmp_path / artifact["prediction_files"]["package"]["path"]
        ),
        "original_predictions": sha256_path(
            tmp_path / artifact["prediction_files"]["original"]["path"]
        ),
    }
    assert artifact["source_commits"] == {
        "package": "package-commit",
        "original": "original-commit",
    }
    assert artifact["comparisons"]["metrics"]["pos.left"]["verdict"] == "pass"
    assert artifact["systems"]["package"]["prediction_count"] == 1
    assert artifact["systems"]["package"]["tf32_settings"] == package["tf32_settings"]
    assert artifact["comparisons"]["tf32_settings"] == {
        "package": package["tf32_settings"],
        "original": original["tf32_settings"],
    }
    assert artifact["comparisons"]["predictions"]["pairing_rule"] == (
        "task,batch,row_within_batch"
    )


def test_prediction_comparison_pairs_by_key_and_rejects_invalid_records() -> None:
    original = [_record("pos", {"left": [row]}, row) for row in range(2)]
    comparison = _compare_predictions(list(reversed(original)), original)
    assert comparison["bitwise_fields_equal"]
    with pytest.raises(ValueError, match=r"missing prediction key \('pos', 0, 1\)"):
        _compare_predictions(original[:1], original)
    with pytest.raises(ValueError, match=r"extra prediction key \('pos', 0, 1\)"):
        _compare_predictions(original, original[:1])
    with pytest.raises(ValueError, match=r"duplicate prediction key \('pos', 0, 0\)"):
        _compare_predictions([original[0], original[0]], original[:1])
    comparison = _compare_predictions([_record("pos", {"left": [2]})], original[:1])
    assert comparison["verdict"] == "fail"
    assert comparison["mismatched_keys"] == [["pos", 0, 0]]


def test_continuous_prediction_drift_is_recorded_and_bitwise_fields_still_gate() -> (
    None
):
    original = [_record("img", {"image_embedding": [[0.0, 1.0]], "type": [1]})]
    spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }
    candidate = [_record("img", {"image_embedding": [[2e-5, 1.0]], "type": [1]})]
    comparison = _compare_predictions(candidate, original, spec)
    assert comparison["verdict"] == "pass"
    field = comparison["fields"]["image_embedding"]
    assert field["mode"] == "recorded"
    assert "verdict" not in field
    assert field["distribution"]["absolute"]["max"] == pytest.approx(2e-5)
    assert field["distribution"]["relative"]["max"] == {"$flex_dm_float": "+inf"}
    assert {"p50", "p99", "p99.9", "max"} <= set(field["distribution"]["absolute"])
    assert {"absolute", "relative", "float32_ulp"} <= set(field["distribution"])
    assert comparison["fields"]["type"]["mode"] == "bitwise"

    candidate = [_record("img", {"image_embedding": [[2e-5, 1.0]], "type": [2]})]
    assert _compare_predictions(candidate, original, spec)["verdict"] == "fail"


def test_float32_ulp_distance_is_symmetric_and_treats_signed_zero_as_equal() -> None:
    lower = np.nextafter(np.float32(1.0), np.float32(0.0))
    one = np.array([1.0], dtype=np.float32)
    below_one = np.array([lower], dtype=np.float32)
    forward = _prediction_difference_distribution([one], [below_one])
    reverse = _prediction_difference_distribution([below_one], [one])

    assert forward["float32_ulp"]["max"] == 1
    assert reverse["float32_ulp"]["max"] == 1

    signed_zero = _prediction_difference_distribution(
        [np.array([-0.0], dtype=np.float32)],
        [np.array([0.0], dtype=np.float32)],
    )
    assert signed_zero["float32_ulp"]["max"] == 0

    negative_subnormal = np.nextafter(np.float32(-0.0), np.float32(-1.0))
    negative_zero_neighbor = _prediction_difference_distribution(
        [np.array([negative_subnormal], dtype=np.float32)],
        [np.array([-0.0], dtype=np.float32)],
    )
    assert negative_zero_neighbor["float32_ulp"]["max"] == 1


@pytest.mark.parametrize(("difference", "passed"), ((0.04, True), (0.06, False)))
def test_continuous_metric_uses_measured_per_element_bound(
    difference: float, passed: bool
) -> None:
    original = _record(
        "img",
        {"image_embedding": [[1.0, 0.0], [0.1, 0.0], [1.0, 0.0]], "type": [1, 1, 2]},
    )
    package = _record(
        "img",
        {"image_embedding": [[1.1, 0.0], [0.1, 0.0], [0.0, 0.0]], "type": [1, 1, 2]},
    )
    field_spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }
    bounds = _continuous_metric_bounds(
        [package],
        [original],
        "crello",
        field_spec,
        {"img": {"image_embedding": 0.5 + difference}},
        {"img": {"image_embedding": 0.5}},
    )
    assert bounds["img.image_embedding"] == pytest.approx(0.05)
    comparisons, metric_passed = _compare_metrics(
        {"img": {"image_embedding": 0.5 + difference}},
        {"img": {"image_embedding": 0.5}},
        bounds,
    )
    assert metric_passed is passed
    assert comparisons["img.image_embedding"]["mode"] == "tolerance"
    assert comparisons["img.image_embedding"][
        "maximum_absolute_difference"
    ] == pytest.approx(difference)
    assert comparisons["img.image_embedding"]["propagated_bound"] == pytest.approx(0.05)


def test_elem_continuous_metric_uses_elem_records() -> None:
    original = _record(
        "elem",
        {"image_embedding": [[1.0, 0.0], [0.1, 0.0]], "type": [1, 1]},
    )
    package = _record(
        "elem",
        {"image_embedding": [[1.1, 0.0], [0.1, 0.0]], "type": [1, 1]},
    )
    field_spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }

    bounds = _continuous_metric_bounds(
        [package],
        [original],
        "crello",
        field_spec,
        {"elem": {"image_embedding": 0.55}},
        {"elem": {"image_embedding": 0.5}},
    )

    assert bounds["elem.image_embedding"] == pytest.approx(0.05)


def test_all_feat_bound_skips_continuous_fields_outside_task_group() -> None:
    attr_package = _record("attr", {"image_embedding": [[0.5, 0.0]], "type": [1]})
    attr_original = _record("attr", {"image_embedding": [[0.4, 0.0]], "type": [1]})
    image_package = _record("img", {"image_embedding": [[1.05, 0.0]], "type": [1]})
    image_original = _record("img", {"image_embedding": [[1.0, 0.0]], "type": [1]})
    field_spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }
    package_metrics = {
        "attr": {"image_embedding": math.nan},
        "img": {"image_embedding": 0.55},
    }
    original_metrics = {
        "attr": {"image_embedding": math.nan},
        "img": {"image_embedding": 0.5},
    }

    bounds = _continuous_metric_bounds(
        [attr_package, image_package],
        [attr_original, image_original],
        "crello",
        field_spec,
        package_metrics,
        original_metrics,
    )

    assert bounds == {"img.image_embedding": pytest.approx(0.05)}


def test_empty_continuous_metric_uses_undefined_rule() -> None:
    empty = _record("elem", {"image_embedding": [], "type": []})
    field_spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }
    metrics = {"elem": {"image_embedding": math.nan}}

    bounds = _continuous_metric_bounds(
        [empty], [empty], "crello", field_spec, metrics, metrics
    )
    comparisons, passed = _compare_metrics(metrics, metrics, bounds)

    assert bounds == {}
    assert passed
    assert comparisons["elem.image_embedding"]["undefined"]


def test_empty_continuous_metric_with_defined_value_fails_by_key() -> None:
    empty = _record("elem", {"image_embedding": [], "type": []})
    field_spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }

    with pytest.raises(
        ValueError, match=r"elem\.image_embedding metric elements are empty"
    ):
        _continuous_metric_bounds(
            [empty],
            [empty],
            "crello",
            field_spec,
            {"elem": {"image_embedding": 0.5}},
            {"elem": {"image_embedding": math.nan}},
        )


def test_continuous_metric_key_missing_on_one_side_fails() -> None:
    empty = _record("elem", {"image_embedding": [], "type": []})
    field_spec = {
        "image_embedding": {
            "width": 2,
            "condition_key": "type",
            "allowed_condition_ids": (1,),
        }
    }

    with pytest.raises(ValueError, match="metric key sets must match"):
        _continuous_metric_bounds(
            [empty],
            [empty],
            "crello",
            field_spec,
            {"elem": {"image_embedding": math.nan}},
            {"elem": {"other": math.nan}},
        )


def test_tf32_getter_values_are_disabled_and_recordable(monkeypatch) -> None:
    class Experimental:
        enabled = True

        @classmethod
        def enable_tensor_float_32_execution(cls, enabled: bool) -> None:
            cls.enabled = enabled

        @classmethod
        def tensor_float_32_execution_enabled(cls) -> bool:
            return cls.enabled

    class Tensorflow:
        class config:
            experimental = Experimental

    import flex_dm.evaluation as evaluation_module

    monkeypatch.setattr(
        evaluation_module.torch.backends.cuda.matmul, "allow_tf32", True
    )
    monkeypatch.setattr(evaluation_module.torch.backends.cudnn, "allow_tf32", True)
    assert _configure_tf32_for_evaluation() == {
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    assert _configure_tensorflow_tf32(Tensorflow) == {
        "tensor_float_32_execution_enabled": False,
    }


def test_metric_comparison_obeys_two_ulp_and_rejects_empty() -> None:
    higher = math.nextafter(math.nextafter(1.0, math.inf), math.inf)
    metrics = {"pos": {"left": 1.0}}
    comparisons, passed = _compare_metrics(metrics, {"pos": {"left": higher}})

    comparison = comparisons["pos.left"]
    assert passed and comparison["absolute_difference"] <= comparison["two_ulp_bound"]
    with pytest.raises(ValueError, match="non-empty"):
        _compare_metrics({}, {})


def test_two_ulp_protocol_boundary_passes() -> None:
    # docs/training-reproduction.md:58 defines the 2-ULP pass formula.
    reference = {"pos": {"left": 1.0}}
    assert _compare_metrics(reference, {"pos": {"left": 1.0 - 2**-51}})[1]


@pytest.mark.parametrize("value", (math.nan, math.inf, -math.inf))
def test_matching_undefined_metrics_pass_and_are_marked(value: float) -> None:
    comparisons, passed = _compare_metrics(
        {"pos": {"left": value}}, {"pos": {"left": value}}
    )

    assert passed
    assert comparisons["pos.left"]["undefined"] is math.isnan(value)
    assert comparisons["pos.left"]["non_finite"] is True
    assert comparisons["pos.left"]["verdict"] == "pass"


@pytest.mark.parametrize(
    ("package_value", "original_value"),
    (
        (math.nan, 1.0),
        (math.nan, math.inf),
        (math.inf, -math.inf),
    ),
)
def test_undefined_metric_mismatch_fails(
    package_value: float, original_value: float
) -> None:
    comparisons, passed = _compare_metrics(
        {"pos": {"left": package_value}}, {"pos": {"left": original_value}}
    )

    assert not passed
    assert comparisons["pos.left"]["undefined"] is (
        math.isnan(package_value) or math.isnan(original_value)
    )
    assert comparisons["pos.left"]["verdict"] == "fail"


def test_non_finite_prediction_error_names_field(tmp_path: Path) -> None:
    from vendor_parity.run_evaluation_parity import _write_predictions

    with pytest.raises(ValueError, match=r"predictions\[0\].left\[0\].*finite"):
        _write_predictions(
            tmp_path / "predictions.json",
            [{"left": [math.nan]}],
        )


def test_metric_json_encoding_is_valid_and_lossless_for_non_finite_values() -> None:
    metrics = {"task": {"nan": math.nan, "positive": math.inf, "negative": -math.inf}}

    encoded = encode_metric_json(metrics)
    serialized = json.dumps(encoded, allow_nan=False)
    decoded = decode_metric_json(json.loads(serialized))

    assert math.isnan(decoded["task"]["nan"])
    assert decoded["task"]["positive"] == math.inf
    assert decoded["task"]["negative"] == -math.inf


@pytest.mark.parametrize("field", ("prediction_count", "out_of_bounds_count"))
def test_validation_rejects_boolean_counts(field: str) -> None:
    result = {
        "predictions": [{}],
        "prediction_count": 1,
        "out_of_bounds_count": 0,
        "prediction_frame": "original_input",
        "tf32_settings": {
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
        },
        "metrics": {"pos": {"left": 1.0}},
    }
    result[field] = True

    with pytest.raises(ValueError, match="counts"):
        _validate_system(result, "fixture")


def test_adapter_requires_all_shared_argument_tokens(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="all shared argument tokens"):
        _run_adapter(f"{sys.executable} -c pass", {}, tmp_path / "result.json")


def test_metric_mismatch_makes_harness_exit_nonzero(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("weights.bin", "inputs.json", "runner.py")]
    weights, inputs, runner = paths
    weights.write_bytes(b"weights")
    inputs.write_bytes(b"inputs")
    runner.write_text(
        "import argparse, json\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--value', type=float)\n"
        "p.add_argument('--tf32-kind')\n"
        "p.add_argument('--output')\n"
        "a = p.parse_known_args()[0]\n"
        "json.dump({'predictions': [], 'prediction_count': 0, "
        "'out_of_bounds_count': 0, 'prediction_frame': 'original_input', "
        "'tf32_settings': ({'matmul_allow_tf32': False, 'cudnn_allow_tf32': False} "
        "if a.tf32_kind == 'package' else "
        "{'tensor_float_32_execution_enabled': False}), "
        "'metrics': {'pos': {'left': a.value}}}, open(a.output, 'w'))\n",
        encoding="utf-8",
    )
    base = [
        sys.executable,
        str(Path(__file__).with_name("run_evaluation_parity.py")),
        "--weights",
        str(weights),
        "--inputs",
        str(inputs),
        "--settings",
        '{"dataset_name":"rico","task_mode":"all_feat","seed":0}',
        "--package-source-commit",
        "package-commit",
        "--original-source-commit",
        "original-commit",
    ]

    def adapter_command(value: str, tf32_kind: str) -> str:
        return f"{sys.executable} {runner} --value {value} --tf32-kind {tf32_kind} --output {{output}} --weights {{weights}} --inputs {{inputs}} --settings {{settings}}"

    result = subprocess.run(
        [
            *base,
            "--package-command",
            adapter_command("0.5", "package"),
            "--original-command",
            adapter_command("0.75", "original"),
            "--artifact",
            str(tmp_path / "artifact.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    artifact = json.loads((tmp_path / "artifact.json").read_text(encoding="utf-8"))
    assert artifact["comparisons"]["metrics"]["pos.left"]["verdict"] == "fail"
