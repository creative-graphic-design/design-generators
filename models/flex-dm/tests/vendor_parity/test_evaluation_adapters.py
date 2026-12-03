from vendor_parity.evaluation_adapters import (
    _arguments,
    _build_result,
    _read_settings,
    _records_from_batch,
)


def test_adapter_uses_runner_arguments_and_pins_seed() -> None:
    settings = '{"dataset_name":"crello","task_mode":"elem","seed":0}'
    argv = ["--weights=w", "--inputs=i", f"--settings={settings}", "--output=o"]
    args = _arguments("fixture").parse_args(argv)
    assert _read_settings(args.settings)["seed"] == 0


def test_adapter_predictions_are_trimmed_and_count_original_frame_bounds() -> None:
    predictions = {
        "left": [[60, 1], [2, 30]],
        "top": [[2, 1], [2, 1]],
        "width": [[8, 1], [8, 1]],
        "height": [[2, 1], [2, 1]],
    }
    records = _records_from_batch("elem", 0, predictions, [1, 1])
    result = _build_result(records, {"elem": {"left": 1.0}})

    assert (records[0]["task"], records[0]["predictions"]["left"]) == ("elem", [60, 30])
    assert (result["prediction_count"], result["out_of_bounds_count"]) == (1, 1)
    assert result["metrics"] == {"elem": {"left": 1.0}}
