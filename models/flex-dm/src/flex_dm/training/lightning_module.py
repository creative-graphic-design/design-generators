"""Lightning training module for Flex-DM masked document modeling."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import os
from pathlib import Path
from typing import Literal

from jaxtyping import Bool, Float, Int, Shaped
from lightning.pytorch import LightningModule
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import Optimizer
from traingen.lightning.steps import finish_training_step, log_validation_loss
from traingen.optim import KerasAdam, clip_gradients_by_norm

from ..configuration_flex_dm import FlexDmColumnSpec, FlexDmConfig
from ..masking import get_seq_mask
from ..modeling_flex_dm import (
    FlexDmForMaskedDocumentModeling,
    _gather_sequence,
    _sort_indices,
)
from .masking import prepare_training_batch, sample_training_tasks
from .paired_replay import MASK_KEY_PREFIX, TASK_IDS_KEY


def _checkpoint_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _select_sorted_sequence(
    values: Mapping[str, Shaped[Tensor, "..."]],
    sorted_values: Mapping[str, Shaped[Tensor, "..."]],
    columns: Mapping[str, FlexDmColumnSpec],
    sort_flag: Bool[Tensor, "batch"],
) -> dict[str, Shaped[Tensor, "..."]]:
    return {
        key: torch.where(
            sort_flag.view(-1, *((1,) * (value.ndim - 1))), sorted_values[key], value
        )
        if columns[key]["is_sequence"]
        else value
        for key, value in values.items()
    }


def _total_score(
    config: FlexDmConfig,
    logits: Mapping[str, Shaped[Tensor, "..."]],
    labels: Mapping[str, Shaped[Tensor, "..."]],
    masks: Mapping[str, Shaped[Tensor, "..."]],
    task_ids: Int[Tensor, "batch"] | None,
) -> Float[Tensor, ""]:
    columns = config.input_columns
    if columns is None:
        raise RuntimeError("Flex-DM validation requires input columns")

    if config.dataset_name == "rico" and task_ids is not None:
        sort_flag = task_ids == config.task_names.index("pos")
        label_indices = _sort_indices(
            labels, columns, labels["length"], from_logits=False
        )
        prediction_indices = _sort_indices(
            logits, columns, labels["length"], from_logits=True
        )
        sorted_labels = _gather_sequence(labels, columns, label_indices)
        sorted_logits = _gather_sequence(logits, columns, prediction_indices)
        labels = _select_sorted_sequence(labels, sorted_labels, columns, sort_flag)
        logits = _select_sorted_sequence(logits, sorted_logits, columns, sort_flag)

    sequence_key = next(key for key, column in columns.items() if column["is_sequence"])
    sequence_mask = get_seq_mask(labels["length"], maxlen=logits[sequence_key].shape[1])
    total = logits[sequence_key].new_zeros(())
    for key, column in columns.items():
        if column.get("demo_only", False) or not column["is_sequence"]:
            continue

        prediction = logits[key][:, : sequence_mask.shape[1]]
        target = labels[key]
        if column["type"] == "categorical":
            score = prediction.argmax(dim=-1).eq(target).to(torch.float32)
        else:
            score = (
                F.cosine_similarity(target, prediction, dim=-1) * 0.5 + 0.5
            ).unsqueeze(-1)

        weight = masks[key].unsqueeze(-1).to(device=score.device, dtype=score.dtype)
        condition = column.get("loss_condition")
        if condition is not None:
            condition_labels = labels[condition["key"]].squeeze(-1).long()
            condition_mask = torch.as_tensor(condition["mask"], device=score.device)[
                condition_labels
            ]
            weight = weight * condition_mask.unsqueeze(-1).to(score.dtype)

        weight = weight * sequence_mask.unsqueeze(-1).to(score.dtype)
        numerator = (score * weight).sum()
        denominator = weight.expand_as(score).sum()
        total = total + torch.where(
            denominator == 0, numerator.new_ones(()), numerator / denominator
        )

    return total / len(columns)


class FlexDmTrainingModule(LightningModule):
    """Train Flex-DM from a fresh config or a per-seed initializer checkpoint."""

    def __init__(
        self,
        model_config_name_or_path: str,
        recipe: Literal["imp", "exp_ft"],
        masking_method: str,
        initializer_checkpoint_path: str | None = None,
        paired_replay: bool = False,
        paired_initializer_path: str | None = None,
    ) -> None:
        """Initialize the selected recipe and record its seed initializer."""
        super().__init__()
        if recipe not in ("imp", "exp_ft"):
            raise ValueError(f"unsupported Flex-DM recipe: {recipe}")

        if recipe == "imp" and initializer_checkpoint_path is not None:
            raise ValueError("imp recipe must start from fresh model parameters")

        if recipe == "exp_ft" and initializer_checkpoint_path is None:
            raise ValueError(
                "initializer_checkpoint_path is required for exp_ft recipe"
            )

        if paired_replay != (paired_initializer_path is not None) or (
            paired_replay and recipe != "imp"
        ):
            raise ValueError("paired replay initialization is IMP-only")

        self.paired_replay = paired_replay
        config = FlexDmConfig.from_pretrained(
            model_config_name_or_path, masking_method=masking_method
        )
        self.model = FlexDmForMaskedDocumentModeling(config)
        self.model.train()
        self.resolved_initializer_checkpoint_path: Path | None = None
        self.initializer_checkpoint_sha256: str | None = None
        if initializer_checkpoint_path is not None:
            initializer_path = (
                Path(initializer_checkpoint_path).expanduser().resolve(strict=True)
            )
            checkpoint = torch.load(
                initializer_path, map_location="cpu", weights_only=False
            )
            if not isinstance(checkpoint, dict) or not isinstance(
                checkpoint.get("state_dict"), dict
            ):
                raise ValueError("initializer must be a Lightning checkpoint")

            state_dict = {
                key.removeprefix("model."): value
                for key, value in checkpoint["state_dict"].items()
                if key.startswith("model.")
            }
            if not state_dict:
                raise ValueError("initializer checkpoint has no Flex-DM model weights")

            self.model.load_state_dict(state_dict, strict=True)
            self.resolved_initializer_checkpoint_path = initializer_path
            self.initializer_checkpoint_sha256 = _checkpoint_digest(initializer_path)

        self.resolved_paired_initializer_path: Path | None = None
        self.paired_initializer_sha256: str | None = None
        if paired_initializer_path is not None:
            paired_path = (
                Path(paired_initializer_path).expanduser().resolve(strict=True)
            )
            if paired_path.suffix != ".safetensors" or not paired_path.is_file():
                raise ValueError("paired initializer must be a model.safetensors file")

            from safetensors.torch import load_file

            self.model.load_state_dict(
                load_file(str(paired_path), device="cpu"), strict=True
            )
            self.resolved_paired_initializer_path = paired_path
            self.paired_initializer_sha256 = _checkpoint_digest(paired_path)

        self.save_hyperparameters()
        self.hparams["resolved_initializer_checkpoint_path"] = (
            str(self.resolved_initializer_checkpoint_path)
            if self.resolved_initializer_checkpoint_path is not None
            else None
        )
        self.hparams["initializer_checkpoint_sha256"] = (
            self.initializer_checkpoint_sha256
        )
        self.hparams["resolved_paired_initializer_path"] = (
            str(self.resolved_paired_initializer_path)
            if self.resolved_paired_initializer_path is not None
            else None
        )
        self.hparams["paired_initializer_sha256"] = self.paired_initializer_sha256
        self.latest_step_trace: dict[str, Shaped[Tensor, "..."]] = {}

    def on_fit_start(self) -> None:
        """Disable TF32 before the first training or validation step."""
        if self.paired_replay:
            raise RuntimeError("paired replay requires corruption deltas")

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if (
            os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
            or torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cudnn.allow_tf32
        ):
            raise RuntimeError(
                "Flex-DM training requires TF32 to be disabled; launch with "
                "NVIDIA_TF32_OVERRIDE=0"
            )

    def prepare_batch(
        self, batch: Mapping[str, Shaped[Tensor, "..."]]
    ) -> tuple[
        dict[str, Shaped[Tensor, "..."]],
        dict[str, Shaped[Tensor, "..."]],
        dict[str, Shaped[Tensor, "..."]],
        Int[Tensor, "batch"],
    ]:
        """Sample a task and prepare its inputs, labels, and masks."""
        replay_keys = {
            key
            for key in batch
            if key == TASK_IDS_KEY or key.startswith(MASK_KEY_PREFIX)
        }
        if self.paired_replay:
            if TASK_IDS_KEY not in replay_keys:
                raise ValueError("paired replay requires a tape batch")

            columns = self.model.config.input_columns
            if columns is None:
                raise RuntimeError("paired replay requires model input columns")

            replay_masks = {
                key[len(MASK_KEY_PREFIX) :]: batch[key]
                for key in replay_keys
                if key.startswith(MASK_KEY_PREFIX)
            }
            tasks = batch[TASK_IDS_KEY]
            if set(replay_masks) != set(columns):
                raise ValueError("taped task or mask features do not match the model")

            inputs = {
                key: value for key, value in batch.items() if key not in replay_keys
            }
            if tasks.ndim != 1 or tasks.shape[0] != inputs["length"].shape[0]:
                raise ValueError("taped task count does not match the input batch")

            masks = replay_masks
            for key, column in columns.items():
                expected = (
                    inputs[key].shape[:-1]
                    if column["is_sequence"]
                    else inputs[key].shape[:1]
                )
                if masks[key].shape != expected:
                    raise ValueError(f"taped mask shape mismatch for {key}")

            modified = dict(inputs)
            modified["task"] = tasks.to(inputs["length"].device).unsqueeze(-1)
            return inputs, modified, masks, tasks.to(inputs["length"].device)

        if replay_keys:
            raise ValueError("a replay tape batch requires paired_replay=True")

        task_ids = sample_training_tasks(
            self.model.config.task_names,
            self.model.config.masking_method,
            batch_size=batch["length"].shape[0],
        ).to(batch["length"].device)
        targets, modified_inputs, masks = prepare_training_batch(
            batch,
            self.model.config.input_columns,
            task_ids,
            attribute_groups=self.model.config.attribute_groups,
            input_dtype=self.model.config.input_dtype,
        )
        return modified_inputs, targets, masks, task_ids

    def training_step(
        self, batch: dict[str, Shaped[Tensor, "..."]], batch_idx: int
    ) -> Float[Tensor, ""]:
        """Compute one source-matched masked training objective."""
        del batch_idx
        inputs, labels, masks, task_ids = self.prepare_batch(batch)
        output = self.model(
            inputs=inputs,
            labels=labels,
            masks=masks,
            task_ids=task_ids,
        )
        if (
            output.loss is None
            or output.loss_components is None
            or output.l2_loss is None
        ):
            raise RuntimeError("Flex-DM training requires task losses and L2 loss")

        losses = {**output.loss_components, "l2": output.l2_loss}
        trace = {"task_ids": task_ids.detach()}
        total, self.latest_step_trace = finish_training_step(self, losses, trace)
        return total

    def validation_step(
        self, batch: dict[str, Shaped[Tensor, "..."]], batch_idx: int
    ) -> Float[Tensor, ""]:
        """Evaluate the same masked objective without updating weights."""
        del batch_idx
        inputs, labels, masks, task_ids = self.prepare_batch(batch)
        output = self.model(
            inputs=inputs,
            labels=labels,
            masks=masks,
            task_ids=task_ids,
        )
        if output.loss is None:
            raise RuntimeError("Flex-DM validation requires a loss")

        if output.logits is None:
            raise RuntimeError("Flex-DM validation requires logits")

        log_validation_loss(self, output.loss)
        self.log(
            "val_total_score",
            _total_score(self.model.config, output.logits, labels, masks, task_ids),
            on_step=False,
            on_epoch=True,
            batch_size=1,
        )

        return output.loss

    def configure_optimizers(self) -> Optimizer:
        """Return Keras 2 Adam at the released Flex-DM learning rate."""
        return KerasAdam(
            self.model.parameters(),
            lr=1e-4,
            betas=(0.9, 0.999),
            eps=1e-7,
        )

    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Apply Keras per-parameter clipping before the Adam update."""
        del optimizer, gradient_clip_algorithm
        if gradient_clip_val not in (None, 0.0):
            raise ValueError("Flex-DM uses per-parameter clip_norm=1.0")

        # Match the reference's independent Keras clipnorm for each parameter.
        clip_gradients_by_norm(self.model.parameters(), max_norm=1.0)
