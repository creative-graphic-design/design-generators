# traingen

![package](https://img.shields.io/static/v1?label=package&message=traingen&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![runtime](https://img.shields.io/static/v1?label=runtime&message=torch&color=informational&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

`traingen` contains shared training utilities for [design-generators](https://github.com/creative-graphic-design/design-generators) packages that train models locally. It keeps reusable [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) CLI integration points out of individual model packages while leaving model-specific data modules, losses, and training loops in `models/*`.

Use `traingen` for generic training infrastructure such as [LightningCLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html) helpers. Use [`traingen-parity`](https://github.com/creative-graphic-design/design-generators/tree/main/lib/traingen-parity) for deterministic trace capture and reference/target comparison reports.

`traingen.optim.KerasAdam` implements the update order and epsilon placement used by Keras 2 Adam. CanvasVAE and PixelVAE use it when comparing TensorFlow training updates with their PyTorch models.

## Install

Install from outside the workspace with pip's direct-reference subdirectory form:

```bash
pip install "traingen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/traingen"
```

From a workspace checkout:

```bash
uv sync --package traingen
```

## API

Run a model-agnostic LightningCLI from a training YAML that declares
`model.class_path` and `data.class_path`.

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/smoke.yaml
```

Create package-local LightningCLI subclasses only when a model package needs
custom CLI arguments or defaults that cannot live in YAML.

```bash
uv run --package traingen python
```

```python
from traingen.lightning.cli import lightning_cli_class


class MyLightningCLI(lightning_cli_class()):
    pass
```

Use `traingen.lightning.steps` for generic Lightning loss reduction and logging in model training steps.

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
- Keep deterministic comparison logic in `traingen-parity` so regular training helpers do not depend on parity-only behavior.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/api/libraries/traingen/)
