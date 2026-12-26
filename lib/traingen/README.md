# traingen

![package](https://img.shields.io/static/v1?label=package&message=traingen&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![runtime](https://img.shields.io/static/v1?label=runtime&message=torch&color=informational&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

`traingen` holds the training code that the model packages in [design-generators](https://github.com/creative-graphic-design/design-generators) share. Use it to start training from a YAML file, or to write a training module for a new package. Data loading, losses, and training loops for one model stay in `models/*`.

- `traingen fit` trains any model that a YAML file describes, through [LightningCLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html).
- `traingen.lightning` has helpers for the CLI, loss logging, and loss reduction in [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/).
- `traingen.checkpointing` saves and restores training state in checkpoints that load with PyTorch's `weights_only` mode.
- `traingen.optim.KerasAdam` is Adam as Keras 2 computes it, with its update order and epsilon placement. CanvasVAE, PixelVAE, and Flex-DM use it because their original code uses TensorFlow.

To compare a training run with the original code, use [`traingen-parity`](https://github.com/creative-graphic-design/design-generators/tree/main/lib/traingen-parity).

## Install

Install directly from this repository:

```bash
pip install "traingen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/traingen"
```

In a clone of the repository, use `uv`:

```bash
uv sync --package traingen
```

## API

Train from a YAML file that names the model and data classes in `model.class_path` and `data.class_path`.

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/smoke.yaml
```

Subclass the CLI in a model package only when it needs command-line arguments or defaults that YAML cannot express.

```bash
uv run --package traingen python
```

```python
from traingen.lightning.cli import lightning_cli_class


class MyLightningCLI(lightning_cli_class()):
    pass
```

Reduce and log losses inside a Lightning module with `traingen.lightning.steps`.

```python
from traingen.lightning.steps import finish_training_step, log_validation_loss


def training_step(self, batch, batch_idx):
    losses = self.compute_losses(batch)
    total, self.latest_step_trace = finish_training_step(self, losses, {})
    return total


def validation_step(self, batch, batch_idx):
    total = self.compute_validation_loss(batch)
    log_validation_loss(self, total)
    return total
```

## Scope

- Keep reusable training utilities here only when more than one package that trains models locally can use them.
- Keep dataset-specific modules, model losses, condition policies, and checkpoint conversion in each model package.
- Keep code that compares two training runs in `traingen-parity`, so that `traingen` does not depend on it.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/api/libraries/traingen/)
- [Shared library architecture](https://github.com/creative-graphic-design/design-generators/blob/main/docs/architecture.md): what belongs in each library
- [Conventions](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md) for outputs and arguments
- [Data sources](https://github.com/creative-graphic-design/design-generators/blob/main/docs/data-sources.md) and [roadmap](https://github.com/creative-graphic-design/design-generators/blob/main/docs/roadmap.md)
