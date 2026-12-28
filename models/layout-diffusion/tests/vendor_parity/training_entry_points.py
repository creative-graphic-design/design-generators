"""Run the real training commands of both systems and record every optimizer update.

The original runs its own ``scripts/train.py`` and this package runs ``traingen fit``.
The hooks here only read values. A runner that changes something, such as the random
state before an update, does so through ``Recorder.before_losses``.
"""

from __future__ import annotations

import functools
import hashlib
import os
import runpy
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import torch
from layout_diffusion.modeling_layout_diffusion import LayoutDiffusionTransformer
from layout_diffusion.training.lightning_module import LayoutDiffusionTrainingModule
from layout_diffusion_training_reference import (
    PROJECT_ROOT,
    _add_vendor_to_path,
    _install_single_rank_mpi_stub,
    _patched_vendor_tree,
)
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)

CONFIG = (
    Path("models")
    / "layout-diffusion"
    / "configs"
    / "training"
    / "layout_diffusion_rico25_full.yaml"
)
ORIGINAL_DATA = (
    PROJECT_ROOT
    / ".cache"
    / "layout-diffusion"
    / "original"
    / "data"
    / "processed_datasets"
    / "RICO_ltrb_lex"
)
# The RICO25 training command of the original README with one process, as in
# TRAINING.md. The check of the batch order also builds its command from this list.
ORIGINAL_ARGUMENTS = (
    "--model_arch transformer --modality e2e-tgt --experiment random "
    "--save_interval 50000 --lr 4e-5 --lr_anneal_steps 175000 --batch_size 64 "
    "--dropout 0.1 --weight_decay 0.0 --diffusion_steps 200 "
    "--noise_schedule gaussian_refine_pow2.5 --use_kl False --learn_sigma False "
    "--aux_loss True --alignment_loss False --rescale_timesteps False "
    "--predict_xstart True --training_mode discrete1 --seq_length 121 "
    "--num_channels 128 --padding_mode pad --vocab_size 159 --submit False"
).split()


class RunFinished(Exception):
    """Leave a training command before the first update that is not recorded."""


def sha256_tensors(*tensors: torch.Tensor) -> str:
    """Hash dtype, shape and bytes of tensors."""
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().contiguous().cpu()
        digest.update(f"{value.dtype}{tuple(value.shape)}".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())

    return digest.hexdigest()


def sha256_files(paths: Sequence[Path], root: Path) -> str:
    """Hash the names and contents of files."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())

    return digest.hexdigest()


def provenance() -> dict[str, str | bool]:
    """Describe the exact sources, data, libraries and GPU of a run."""
    tree = _patched_vendor_tree()
    package = PROJECT_ROOT / "models" / "layout-diffusion"
    package_files = [*package.glob("src/**/*.py"), PROJECT_ROOT / CONFIG]
    git = functools.partial(
        subprocess.run, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    )
    return {
        "source_commit": git(["git", "rev-parse", "HEAD"]).stdout.strip(),
        "package_sha256": sha256_files(package_files, PROJECT_ROOT),
        "runner_sha256": sha256_files(
            [*Path(__file__).parent.glob("*.py")], Path(__file__).parent
        ),
        "original_sha256": sha256_files([*tree.glob("**/*.py")], tree),
        "original_data_sha256": sha256_files(
            [ORIGINAL_DATA / "src1_train.txt"], ORIGINAL_DATA
        ),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }


def assert_tf32_disabled() -> dict[str, str | bool]:
    """Stop unless the environment and both PyTorch switches turn TF32 off."""
    state: dict[str, str | bool] = {
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE", "unset"),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }
    if state != {
        "NVIDIA_TF32_OVERRIDE": "0",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }:
        raise RuntimeError(f"TF32 is not disabled: {state}")

    return state


@dataclass
class Recorder:
    """Values of one running training command, read by the shared hooks."""

    system: str
    updates: int
    on_update: Callable[[Recorder], None]
    before_losses: Callable[[Recorder], None] = lambda recorder: None
    record_draws: bool = False
    model: torch.nn.Module | None = None
    update: int = 0
    tokens: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    objectives: list[float] = field(default_factory=list)
    learning_rate: float = 0.0
    draws: list[str] = field(default_factory=list)
    inputs_sha256: str = ""
    model_source: str = ""
    started: bool = False

    def losses_start(self, model: torch.nn.Module, tokens: torch.Tensor) -> None:
        """Note the batch that the next loss is computed from.

        A run ends here and not right after its last optimizer step, because the
        original writes its log between the two.
        """
        if self.update == self.updates:
            raise RunFinished

        self.tokens = tokens.detach().clone()
        self.draws = []
        if self.model is None:
            self.model = model
            self.model_source = cast(str, sys.modules[type(model).__module__].__file__)
            if self.record_draws:
                model.register_forward_pre_hook(self._model_inputs, with_kwargs=True)

        self.before_losses(self)

    def _model_inputs(
        self,
        module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        kwargs: dict[str, torch.Tensor],
    ) -> None:
        del module
        noised, timesteps = (
            args[:2] if args else (kwargs["input_ids"], kwargs["timesteps"])
        )
        self.inputs_sha256 = sha256_tensors(noised, timesteps)

    def draw(self, kind: str, shape: tuple[int, ...], probability: float) -> None:
        """Note a dropout call with the random state that fixes its mask."""
        state = sha256_tensors(torch.cuda.get_rng_state())
        self.draws.append(f"{kind}{shape}{probability}{state}")


_RECORDERS: dict[int, Recorder] = {}


def _recorder() -> Recorder | None:
    return _RECORDERS.get(threading.get_ident())


def _before_step(
    optimizer: torch.optim.Optimizer,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    del args, kwargs
    if recorder := _recorder():
        recorder.learning_rate = float(optimizer.param_groups[0]["lr"])


def _after_step(
    optimizer: torch.optim.Optimizer,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    del optimizer, args, kwargs
    recorder = _recorder()
    if recorder is None:
        return

    recorder.update += 1
    if len(recorder.objectives) != 1:
        raise RuntimeError(
            f"update {recorder.update} used {len(recorder.objectives)} backward passes"
        )

    recorder.on_update(recorder)
    recorder.objectives = []


def install_hooks() -> None:
    """Install the reading hooks once per process."""
    _install_single_rank_mpi_stub()
    _add_vendor_to_path()
    from improved_diffusion.discrete_diffusion import DiffusionTransformer

    original_losses = DiffusionTransformer.training_losses
    package_step = LayoutDiffusionTrainingModule.training_step
    backward = torch.Tensor.backward
    dropout = torch.nn.functional.dropout

    def training_losses(self, model, x, *args, **kwargs):  # noqa: ANN001, ANN202
        if recorder := _recorder():
            recorder.losses_start(getattr(model, "module", model), x)

        return original_losses(self, model, x, *args, **kwargs)

    def training_step(self, batch, batch_idx):  # noqa: ANN001, ANN202
        if recorder := _recorder():
            recorder.losses_start(self.model, batch["input_ids"])

        return package_step(self, batch, batch_idx)

    def recorded_backward(self, *args, **kwargs):  # noqa: ANN001, ANN202
        if recorder := _recorder():
            recorder.objectives.append(float(self.detach()))
            if recorder.record_draws:
                recorder.draw("after-forward", (), 0.0)

        return backward(self, *args, **kwargs)

    def recorded_dropout(input, p=0.5, training=True, inplace=False):  # noqa: A002, ANN001, ANN202
        recorder = _recorder()
        if recorder and recorder.record_draws:
            recorder.draw("dropout", tuple(input.shape), p if training else 0.0)

        return dropout(input, p, training, inplace)

    for owner, name, hook in (
        (DiffusionTransformer, "training_losses", training_losses),
        (LayoutDiffusionTrainingModule, "training_step", training_step),
        (torch.Tensor, "backward", recorded_backward),
        (torch.nn.functional, "dropout", recorded_dropout),
    ):
        setattr(owner, name, hook)

    register_optimizer_step_pre_hook(_before_step)
    register_optimizer_step_post_hook(_after_step)


def original_command(seed: int, output: Path) -> list[str]:
    """Return the original training command, without the interpreter."""
    script = _patched_vendor_tree() / "scripts" / "train.py"
    return [
        str(script),
        *ORIGINAL_ARGUMENTS,
        "--checkpoint_path",
        str(output),
        "--e2e_train",
        str(ORIGINAL_DATA),
        "--seed",
        str(seed),
    ]


def package_command(seed: int, output: Path, extra: Sequence[str] = ()) -> list[str]:
    """Return the training command of this package after ``traingen``."""
    return [
        "fit",
        "--config",
        str(CONFIG),
        f"--seed_everything={seed}",
        f"--trainer.default_root_dir={output}",
        *extra,
    ]


def run_command(recorder: Recorder, command: Sequence[str], output: Path) -> None:
    """Run one training command in this thread until the recorded updates are done."""
    from improved_diffusion import logger
    from traingen.lightning.cli import main as traingen_main

    _RECORDERS[threading.get_ident()] = recorder
    try:
        if recorder.system == "original":
            configure = logger.configure
            logger.configure = functools.partial(configure, dir=str(output / "logger"))
            sys.argv = list(command)
            # The script replaces the start of the data path with this variable, or
            # with "..", because its flag "--submit False" is read as true.
            os.environ["AMLT_DATA_DIR"] = str(_patched_vendor_tree().parent)
            runpy.run_path(command[0], run_name="__main__")
        else:
            traingen_main(list(command))
    except RunFinished:
        return
    finally:
        del _RECORDERS[threading.get_ident()]

    raise RuntimeError(f"{recorder.system} stopped after {recorder.update} updates")


def model_problems(system: str, model_source: str) -> list[str]:
    """Check that a run trained the model class of the system it claims."""
    tree = _patched_vendor_tree().resolve()
    is_original = Path(model_source).resolve().is_relative_to(tree)
    is_package = (
        model_source == sys.modules[LayoutDiffusionTransformer.__module__].__file__
    )
    if (system == "original") is is_original and (system == "package") is is_package:
        return []

    return [f"{system} run trained the model of {Path(model_source).name}"]
