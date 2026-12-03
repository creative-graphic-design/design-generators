"""Run the original Flex-DM evaluation protocol on package checkpoints."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np
import torch
from jaxtyping import Bool, Shaped
from torch import Tensor
from .configuration_flex_dm import FlexDmColumnSpec
from .masking import apply_token, filter_padding, get_initial_masks, get_seq_mask
from .modeling_flex_dm import (
    FlexDmForMaskedDocumentModeling,
    FlexDmModelOutput,
    gather_sequence,
    sort_indices,
)

REFERENCE_COSINE_SQUARED_NORM_EPSILON: Final[float] = 1e-12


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
        if (
            not column["is_sequence"]
            or column.get("demo_only", False)
            or key not in predictions
            or key not in masks
        ):
            continue

        target = labels[key]
        prediction = predictions[key]
        if column["type"] == "categorical":
            score = prediction.argmax(dim=-1).eq(target.long()).to(torch.float32)
        else:
            target = target.to(dtype=prediction.dtype)
            # The reference clamps each squared norm before cosine normalization.
            target_scale = torch.rsqrt(
                target.square()
                .sum(dim=-1, keepdim=True)
                .clamp_min(REFERENCE_COSINE_SQUARED_NORM_EPSILON)
            )
            prediction_scale = torch.rsqrt(
                prediction.square()
                .sum(dim=-1, keepdim=True)
                .clamp_min(REFERENCE_COSINE_SQUARED_NORM_EPSILON)
            )
            cosine = ((target * target_scale) * (prediction * prediction_scale)).sum(
                dim=-1
            )
            score = (cosine + 1.0) * 0.5
            score = score.unsqueeze(-1)

        valid = masks[key] & sequence_mask
        condition = column.get("loss_condition")
        if condition is not None:
            condition_labels = labels[condition["key"]].long().squeeze(-1)
            condition_mask = torch.as_tensor(
                condition["mask"], dtype=torch.bool, device=target.device
            )[condition_labels]
            valid = valid & condition_mask

        weight = valid.unsqueeze(-1).to(dtype=score.dtype)
        while weight.ndim < score.ndim:
            weight = weight.unsqueeze(-1)

        weight = weight.expand_as(score)
        numerator = (score * weight).sum().item()
        denominator = weight.sum().item()
        scores[key] = FlexDmEvaluationScore(
            numerator=float(numerator), denominator=float(denominator)
        )

    return scores


def evaluate_batches(
    model: FlexDmForMaskedDocumentModeling,
    batch_factory: Callable[[], Iterable[Mapping[str, Shaped[Tensor, "..."]]]],
    *,
    task_mode: str,
    device: torch.device | str = "cpu",
    seed: int = 0,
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
                for batch in batch_factory():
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
                    labels_for_score = labels
                    logits_for_score = output.logits

                    # The reference compares RICO position sets after canonical ordering.
                    if model.config.dataset_name == "rico" and task_name == "pos":
                        label_order = sort_indices(
                            labels,
                            model.config.input_columns,
                            labels["length"],
                            from_logits=False,
                        )
                        prediction_order = sort_indices(
                            output.logits,
                            model.config.input_columns,
                            labels["length"],
                            from_logits=True,
                        )
                        labels_for_score = gather_sequence(
                            labels, model.config.input_columns, label_order
                        )
                        logits_for_score = gather_sequence(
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

                task_metrics[task_name] = {
                    key: FlexDmEvaluationScore(total[0], total[1])
                    for key, total in totals.items()
                    if total[1] > 0.0
                }
    finally:
        model.train(was_training)

    return task_metrics


def main() -> None:
    """Load a package checkpoint and score its original Flex-DM test split."""
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path(
            os.environ.get("FLEX_DM_ORIGINAL_ASSET_DIR", ".cache/flex-dm/original")
        ),
    )
    parser.add_argument("--dataset-name", choices=("crello", "rico"), required=True)
    parser.add_argument("--task-mode", choices=("elem", "all_feat"), required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = FlexDmForMaskedDocumentModeling.from_pretrained(args.checkpoint)

    from .training.datamodule import FlexDmDataModule

    batch_size = 1 if args.task_mode == "elem" else args.batch_size
    data_dir = args.asset_dir / "data" / args.dataset_name
    indexed_data_dir = (
        Path(".cache") / "flex-dm" / "evaluation-data" / args.dataset_name
    )
    indexed_data_dir.mkdir(parents=True, exist_ok=True)
    for source in (
        *data_dir.glob("*.tfrecord"),
        data_dir / "count.json",
        data_dir / "vocabulary.json",
    ):
        target = indexed_data_dir / source.name
        if not target.exists():
            target.symlink_to(source.resolve())

    data_module = FlexDmDataModule(
        data_dir=str(indexed_data_dir),
        dataset_name=args.dataset_name,
        batch_size=batch_size,
        shuffle_train=False,
    )
    data_module.setup("test")

    metrics = evaluate_batches(
        model,
        data_module.test_dataloader,
        task_mode=args.task_mode,
        device=device,
        seed=0,
    )
    print(
        json.dumps(
            {
                task: {key: score.score for key, score in values.items()}
                for task, values in metrics.items()
            },
            sort_keys=True,
        )
    )
