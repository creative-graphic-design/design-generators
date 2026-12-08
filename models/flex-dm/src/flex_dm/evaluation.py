"""Run the original Flex-DM evaluation protocol on package checkpoints."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Final, cast

import numpy as np
import torch
from jaxtyping import Bool, Shaped
from torch import Tensor

from .configuration_flex_dm import FlexDmColumnSpec
from .data import resolve_original_data_dir
from .masking import apply_token, filter_padding, get_initial_masks, get_seq_mask
from .modeling_flex_dm import (
    FlexDmForMaskedDocumentModeling,
    FlexDmModelOutput,
    _gather_sequence,
    _sort_indices,
)

REFERENCE_COSINE_SQUARED_NORM_EPSILON: Final[float] = 1e-12
JsonValue = bool | float | int | str | None | list["JsonValue"] | dict[str, "JsonValue"]
_METRIC_FLOAT_TAG = "$flex_dm_float"


def encode_metric_json(value: JsonValue) -> JsonValue:
    """Tag NaN and infinities as ``{"$flex_dm_float": "nan"}`` variants.

    The other tag values are ``"+inf"`` and ``"-inf"``.
    """
    if isinstance(value, dict):
        return {str(key): encode_metric_json(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [encode_metric_json(item) for item in value]

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("metrics must contain only numbers")

    number = float(value)
    if math.isnan(number):
        return {_METRIC_FLOAT_TAG: "nan"}

    if math.isinf(number):
        return {_METRIC_FLOAT_TAG: "+inf" if number > 0 else "-inf"}

    return int(value) if isinstance(value, Integral) else number


def decode_metric_json(value: JsonValue) -> JsonValue:
    """Decode metric numbers tagged by :func:`encode_metric_json`."""
    if isinstance(value, dict):
        if set(value) == {_METRIC_FLOAT_TAG}:
            tag = next(iter(value.values()))
            if tag == "nan":
                return math.nan

            if tag == "+inf":
                return math.inf

            if tag == "-inf":
                return -math.inf

            raise ValueError(f"unknown tagged metric number: {tag!r}")

        return {str(key): decode_metric_json(item) for key, item in value.items()}

    if isinstance(value, list):
        return [decode_metric_json(item) for item in value]

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite metrics must use tagged JSON encoding")

    return value


def validate_finite_prediction_values(
    value: JsonValue, path: str = "predictions"
) -> None:
    """Reject non-finite prediction numbers and identify their output field."""
    if isinstance(value, dict):
        for key, item in value.items():
            validate_finite_prediction_values(item, f"{path}.{key}")

        return

    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            validate_finite_prediction_values(item, f"{path}[{index}]")

        return

    if (
        isinstance(value, Real)
        and not isinstance(value, Integral)
        and not math.isfinite(float(value))
    ):
        raise ValueError(f"prediction field {path} must be finite")


@dataclass(frozen=True, slots=True)
class FlexDmEvaluationScore:
    """One original-style score numerator, denominator, and ratio."""

    numerator: float
    denominator: float

    @property
    def score(self) -> float:
        """Return the per-key score, or NaN when the key has no targets."""
        return self.numerator / self.denominator if self.denominator else math.nan


def _evaluation_tasks(
    task_mode: str,
    attribute_groups: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, Sequence[str] | None], ...]:
    if task_mode == "elem":
        return (("elem", None),)

    if task_mode == "pos":
        return (("pos", attribute_groups["pos"]),)

    if task_mode != "all_feat":
        raise ValueError(f"unsupported Flex-DM evaluation task mode: {task_mode}")

    return tuple(
        (name, keys) for name, keys in attribute_groups.items() if name != "type"
    )


def _prepare_eval_batch(
    batch: Mapping[str, Shaped[Tensor, "..."]],
    input_columns: Mapping[str, FlexDmColumnSpec],
    task_name: str,
    group_keys: Sequence[str] | None,
    device: torch.device,
) -> tuple[
    dict[str, Shaped[Tensor, "..."]],
    dict[str, Shaped[Tensor, "..."]],
    dict[str, Bool[Tensor, "batch elements"]],
]:
    labels = {key: value.to(device) for key, value in batch.items()}
    sequence_length = labels["left"].shape[1]
    sequence_mask = get_seq_mask(labels["length"], maxlen=sequence_length)
    masks = get_initial_masks(input_columns, sequence_mask)

    if task_name == "elem":
        if sequence_mask.shape[0] != 1:
            raise ValueError("elem evaluation requires a batch size of one")

        element_mask = torch.eye(sequence_length, dtype=torch.bool, device=device)
        labels = {
            key: value.repeat_interleave(sequence_length, dim=0)
            for key, value in labels.items()
        }
        sequence_mask = sequence_mask.repeat_interleave(sequence_length, dim=0)
        masks = get_initial_masks(input_columns, sequence_mask)
        for key, column in input_columns.items():
            if column["is_sequence"]:
                masks[key] = element_mask
    else:
        if group_keys is None:
            raise ValueError(f"task {task_name} requires feature keys")

        for key in group_keys:
            if key in masks:
                masks[key] = sequence_mask

    modified = filter_padding(labels, input_columns, sequence_mask)
    for key, column in input_columns.items():
        if column["is_sequence"] and key in masks and masks[key].any():
            modified[key] = apply_token(modified[key], column, masks[key], "masked")

    return labels, modified, masks


def seed_evaluation(seed: int = 0) -> None:
    """Seed the package RNGs corresponding to the reference evaluation seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _capture_prediction_outputs(
    logits: Mapping[str, Shaped[Tensor, "..."]],
    labels: Mapping[str, Shaped[Tensor, "..."]],
    masks: Mapping[str, Bool[Tensor, "..."]],
    input_columns: Mapping[str, FlexDmColumnSpec],
) -> dict[str, JsonValue]:
    output_values: dict[str, JsonValue] = {}
    for key, tensor in logits.items():
        categorical = input_columns[key]["type"] == "categorical"
        prediction = tensor.argmax(dim=-1) if categorical else tensor
        target = labels[key]
        if categorical and target.ndim == prediction.ndim + 1 and target.shape[-1] == 1:
            target = target.squeeze(-1)

        mask = masks[key]
        while mask.ndim < prediction.ndim:
            mask = mask.unsqueeze(-1)

        output_values[key] = cast(
            JsonValue, torch.where(mask, prediction, target).detach().cpu().tolist()
        )

    return output_values


def score_batch(
    labels: Mapping[str, Shaped[Tensor, "..."]],
    predictions: Mapping[str, Shaped[Tensor, "..."]],
    masks: Mapping[str, Bool[Tensor, "batch elements"]],
    input_columns: Mapping[str, FlexDmColumnSpec],
) -> dict[str, FlexDmEvaluationScore]:
    """Compute reference per-key accuracy or cosine scores for one batch."""
    sequence_length = next(iter(predictions.values())).shape[1]
    sequence_mask = get_seq_mask(labels["length"], maxlen=sequence_length)
    scores: dict[str, FlexDmEvaluationScore] = {}

    for key, column in input_columns.items():
        if key not in predictions or key not in masks:
            continue

        if not column["is_sequence"] or column.get("demo_only", False):
            continue

        target = labels[key]
        prediction = predictions[key]
        if column["type"] == "categorical":
            score = prediction.argmax(dim=-1).eq(target.long()).to(torch.float32)
        else:
            target = target.to(dtype=prediction.dtype)
            # The reference clamps each squared norm before cosine normalization.
            cosine = torch.nn.functional.cosine_similarity(
                target,
                prediction,
                dim=-1,
                eps=math.sqrt(REFERENCE_COSINE_SQUARED_NORM_EPSILON),
            )
            score = ((cosine + 1.0) * 0.5).unsqueeze(-1)

        valid = masks[key] & sequence_mask
        condition = column.get("loss_condition")
        if condition is not None:
            valid &= torch.as_tensor(
                condition["mask"], dtype=torch.bool, device=target.device
            )[labels[condition["key"]].long().squeeze(-1)]

        weight = valid.unsqueeze(-1).expand_as(score).to(dtype=score.dtype)
        numerator = (score * weight).sum().item()
        denominator = weight.sum().item()
        scores[key] = FlexDmEvaluationScore(float(numerator), float(denominator))

    return scores


def evaluate_batches(
    model: FlexDmForMaskedDocumentModeling,
    batch_factory: Callable[[], Iterable[Mapping[str, Shaped[Tensor, "..."]]]],
    *,
    task_mode: str,
    device: torch.device | str = "cpu",
    seed: int = 0,
    prediction_callback: Callable[
        [
            str,
            int,
            Mapping[str, Shaped[Tensor, "..."]],
            Mapping[str, Shaped[Tensor, "..."]],
            Mapping[str, Bool[Tensor, "..."]],
        ],
        None,
    ]
    | None = None,
) -> dict[str, dict[str, FlexDmEvaluationScore]]:
    """Evaluate an ordered test stream while retaining separate task scores."""
    seed_evaluation(seed)
    evaluation_device = torch.device(device)
    model.to(evaluation_device)
    was_training = model.training
    model.eval()
    task_metrics: dict[str, dict[str, FlexDmEvaluationScore]] = {}
    tasks = _evaluation_tasks(task_mode, model.config.attribute_groups)

    try:
        with torch.inference_mode():
            for task_name, group_keys in tasks:
                totals: dict[str, list[float]] = {}
                for batch_index, batch in enumerate(batch_factory()):
                    labels, inputs, masks = _prepare_eval_batch(
                        batch,
                        model.config.input_columns,
                        task_name,
                        group_keys,
                        evaluation_device,
                    )
                    task_ids = (
                        torch.full_like(
                            inputs["length"].reshape(-1),
                            model.config.task_names.index(task_name),
                        )
                        if model.config.context == "id"
                        else None
                    )

                    output = model(
                        inputs=inputs,
                        masks=masks,
                        task_ids=task_ids,
                        return_dict=True,
                    )
                    output = cast(FlexDmModelOutput, output)
                    if prediction_callback is not None:
                        prediction_callback(
                            task_name,
                            batch_index,
                            output.logits,
                            labels,
                            masks,
                        )

                    labels_for_score = labels
                    logits_for_score = output.logits

                    # The reference sorts standalone position evaluation (eval.py:104-108).
                    if model.config.dataset_name == "rico" and task_mode == "pos":
                        label_order = _sort_indices(
                            labels,
                            model.config.input_columns,
                            labels["length"],
                            from_logits=False,
                        )
                        prediction_order = _sort_indices(
                            output.logits,
                            model.config.input_columns,
                            labels["length"],
                            from_logits=True,
                        )
                        labels_for_score = _gather_sequence(
                            labels, model.config.input_columns, label_order
                        )
                        logits_for_score = _gather_sequence(
                            output.logits,
                            model.config.input_columns,
                            prediction_order,
                        )

                    batch_scores = score_batch(
                        labels_for_score,
                        logits_for_score,
                        masks,
                        model.config.input_columns,
                    )
                    for key, score in batch_scores.items():
                        total = totals.setdefault(key, [0.0, 0.0])
                        total[0] += score.numerator
                        total[1] += score.denominator

                # The reference emits scores for task keys with no targets.
                task_metrics[task_name] = {
                    key: FlexDmEvaluationScore(total[0], total[1])
                    for key, total in totals.items()
                }
    finally:
        model.train(was_training)

    return task_metrics


def _stage_evaluation_assets(asset_dir: Path, dataset_name: str) -> Path:
    source_dir = resolve_original_data_dir(asset_dir, dataset_name)
    cache_key = hashlib.sha256(str(source_dir).encode("utf-8")).hexdigest()
    indexed_data_dir = Path(".cache") / "flex-dm" / "evaluation-data" / cache_key
    indexed_data_dir.mkdir(parents=True, exist_ok=True)

    for source in (
        *source_dir.glob("*.tfrecord"),
        source_dir / "count.json",
        source_dir / "vocabulary.json",
    ):
        expected = source.resolve(strict=True)
        target = indexed_data_dir / source.name
        if target.is_symlink():
            if target.resolve() == expected:
                continue

            target.unlink()
        elif target.exists():
            raise FileExistsError(target)

        target.symlink_to(expected)

    return indexed_data_dir


def _configure_tf32_for_evaluation() -> dict[str, bool]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def main() -> None:
    """Load a package checkpoint and score its original Flex-DM test split."""
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    asset_dir = Path(
        os.environ.get("FLEX_DM_ORIGINAL_ASSET_DIR", ".cache/flex-dm/original")
    )
    parser.add_argument("--asset-dir", type=Path, default=asset_dir)
    parser.add_argument("--dataset-name", choices=("crello", "rico"), required=True)
    parser.add_argument(
        "--task-mode", choices=("elem", "pos", "all_feat"), required=True
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prediction-output", type=Path)
    parser.add_argument("--tf32-record-output", type=Path)
    args = parser.parse_args()

    tf32_settings = _configure_tf32_for_evaluation()
    if args.tf32_record_output:
        args.tf32_record_output.write_text(
            json.dumps(tf32_settings, sort_keys=True) + "\n", encoding="utf-8"
        )

    model = FlexDmForMaskedDocumentModeling.from_pretrained(args.checkpoint)

    from .training.datamodule import FlexDmDataModule

    batch_size = 1 if args.task_mode == "elem" else args.batch_size
    indexed_data_dir = _stage_evaluation_assets(args.asset_dir, args.dataset_name)

    data_module = FlexDmDataModule(
        data_dir=str(indexed_data_dir),
        dataset_name=args.dataset_name,
        batch_size=batch_size,
        shuffle_train=False,
    )
    data_module.setup("test")

    predictions: list[dict[str, object]] = []

    def capture_predictions(
        task_name: str,
        batch_index: int,
        logits: Mapping[str, Shaped[Tensor, "..."]],
        labels: Mapping[str, Shaped[Tensor, "..."]],
        masks: Mapping[str, Bool[Tensor, "..."]],
    ) -> None:
        predictions.append(
            {
                "task": task_name,
                "batch": batch_index,
                "lengths": labels["length"].reshape(-1).tolist(),
                "outputs": _capture_prediction_outputs(
                    logits, labels, masks, model.config.input_columns
                ),
            }
        )

    metrics = evaluate_batches(
        model,
        data_module.test_dataloader,
        task_mode=args.task_mode,
        device=args.device,
        seed=0,
        prediction_callback=capture_predictions if args.prediction_output else None,
    )
    scores = {
        task: {key: score.score for key, score in values.items()}
        for task, values in metrics.items()
    }
    if args.prediction_output:
        validate_finite_prediction_values(predictions)
        args.prediction_output.write_text(
            json.dumps(predictions, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(encode_metric_json(scores), sort_keys=True, allow_nan=False))
