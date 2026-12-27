# traingen-parity

![package](https://img.shields.io/static/v1?label=package&message=traingen-parity&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![runtime](https://img.shields.io/static/v1?label=runtime&message=torch&color=informational&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

Use `traingen-parity` to check whether two training implementations compute the same thing, for example an original repository and its port in [design-generators](https://github.com/creative-graphic-design/design-generators). You do not need it to run a model. Some packages also use its seed and random-state helpers when they train; their `training` extra installs it.

| Module | What it does |
| --- | --- |
| `trace` | Records named tensors, such as losses and gradients, from one training step. |
| `compare` | Reports the differences between two traces, optimizer states, or data streams. |
| `determinism` | Fixes seeds, applies deterministic settings, and saves and restores random-number state. |
| `perturbation` | Makes tiny changes to float32 weights, to measure how much a run varies on its own. |
| `lockstep` | Decides whether the difference between two runs is larger than that variation. |
| `tensorflow_compat` | Lets reference code written for TensorFlow 2.8 Keras run on TensorFlow 2.15. |

`trace_training_step()` accepts any batch type. The model package chooses which tensors to record.

The [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md) says which comparisons a model package must run and what counts as a match.

## Install

Install directly from this repository. [`traingen`](https://github.com/creative-graphic-design/design-generators/tree/main/lib/traingen) is only needed for the shared training CLI.

```bash
pip install "traingen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/traingen"
pip install "traingen-parity @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/traingen-parity"
```

In a clone of the repository, use `uv`:

```bash
uv sync --package traingen-parity
```

## API

Compare the tensors of one training step.

```bash
uv run --package traingen-parity python
```

```python
import torch
from traingen_parity.compare import compare_step_trace
from traingen_parity.trace import build_step_trace

reference = build_step_trace("reference", {"loss": torch.tensor(0.0)})
target = build_step_trace("target", {"loss": torch.tensor(0.0)})

print(compare_step_trace(reference, target).passed)
```

Fix the seed, save the random-number state, and summarize a tensor.

```python
import torch
from traingen_parity.determinism import (
    DeterminismConfig,
    apply_determinism,
    capture_rng_state,
)
from traingen_parity.trace import summarize_tensor

apply_determinism(DeterminismConfig(seed=1, deterministic_algorithms=False))
state = capture_rng_state()
summary = summarize_tensor(torch.ones(2))

print(bool(state.torch_cpu.numel()))
print(summary.shape)
```

Compare optimizer parameters after one update.

```python
import torch
from traingen_parity.compare import compare_optimizer_step

reference_state = {"weight": torch.ones(2)}
target_state = {"weight": torch.ones(2)}

print(compare_optimizer_step(reference_state, target_state).passed)
```

Let reference code written for TensorFlow 2.8 Keras import its preprocessing layers on TensorFlow 2.15. Call this before you import that code, in an environment that has TensorFlow. It registers `tensorflow.keras.layers.experimental.preprocessing` and renames `mask_value` to `mask_token`.

```python
from traingen_parity.tensorflow_compat import install_keras_preprocessing_compat

install_keras_preprocessing_compat()
```

## Scope

- Keep the modules listed above here. Keep test inputs, names of recorded tensors, and pytest markers for one model in `models/*`.
- Keep ordinary Lightning hooks and the training CLI in `traingen`.
- Import helpers from their modules; the package root re-exports nothing. A TensorFlow process can therefore import `tensorflow_compat` without importing PyTorch, although installing the package still installs PyTorch. `tensorflow_compat` imports TensorFlow only when you call it.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/api/libraries/traingen-parity/)
- [Shared library architecture](https://github.com/creative-graphic-design/design-generators/blob/main/docs/architecture.md): what belongs in each library
- [Conventions](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md) for outputs and arguments
- [Data sources](https://github.com/creative-graphic-design/design-generators/blob/main/docs/data-sources.md) and [roadmap](https://github.com/creative-graphic-design/design-generators/blob/main/docs/roadmap.md)
