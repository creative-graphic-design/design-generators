# traingen-parity

![package](https://img.shields.io/static/v1?label=package&message=traingen%2Dparity&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![runtime](https://img.shields.io/static/v1?label=runtime&message=torch&color=informational&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

`traingen-parity` contains deterministic training-parity primitives for comparing two training implementations in [design-generators](https://github.com/creative-graphic-design/design-generators). It records named tensors from one training step, captures and restores RNG state, applies deterministic runtime settings, and reports tensor differences for step traces, optimizer states, and dataloader streams.

Keep package-specific trace-point selection in the model package. The shared `trace_training_step()` primitive accepts model-owned structured batch types while this library remains agnostic to their schemas.

The repository-wide methodology for S0-S5 training reproduction, topology guards, dataset coverage, seed policy, and evidence recording is defined in the [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md).

## Install

Install from outside the workspace with pip's direct-reference subdirectory form. Install [`traingen`](https://github.com/creative-graphic-design/design-generators/tree/main/lib/traingen) alongside this package when using the shared training CLI.

```bash
pip install "traingen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/traingen"
pip install "traingen-parity @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/traingen-parity"
```

From a workspace checkout:

```bash
uv sync --package traingen-parity
```

## API

Compare exact tensor traces for a single training step.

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

Capture deterministic summaries and RNG state for reproducible parity hooks.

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

Let reference code written for TensorFlow 2.8 Keras import its preprocessing layers on TensorFlow 2.15. Call this before importing that code, in an environment that has TensorFlow installed.

```python
from traingen_parity.tensorflow_compat import install_keras_preprocessing_compat

install_keras_preprocessing_compat()
```

## Scope

- Keep comparison dataclasses, tensor summaries, RNG helpers, and deterministic runtime controls here.
- Keep `traingen_parity.tensorflow_compat` here: `install_keras_preprocessing_compat()` lets reference scripts run TensorFlow 2.8 Keras code on TensorFlow 2.15 by registering `tensorflow.keras.layers.experimental.preprocessing` and renaming `mask_value` to `mask_token`. It imports TensorFlow only when called.
- Import helpers from their submodules (`compare`, `determinism`, `trace`, `tensorflow_compat`); the package root re-exports nothing, so a TensorFlow reference process can import `traingen_parity.tensorflow_compat` without importing PyTorch (the package still installs PyTorch as a dependency).
- Keep model-specific fixture construction, trace-point names, and parity pytest markers in `models/*`.
- Keep routine Lightning hooks and CLI integration in `traingen`.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/api/libraries/traingen-parity/)
