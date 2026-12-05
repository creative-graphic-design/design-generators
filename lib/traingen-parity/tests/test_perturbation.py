import random
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from traingen_parity.perturbation import _state_hash, perturb_float32_parameters_


def test_package_root_import_does_not_import_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, traingen_parity; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize("alias_kind", ["buffer", "tied", "view"])
def test_shared_storage_is_rejected_before_mutation(alias_kind: str) -> None:
    module = nn.Module()
    parameter = nn.Parameter(torch.tensor([1.0, -1.0, 2.0, -2.0]))
    module.register_parameter("weight", parameter)
    if alias_kind == "buffer":
        alias = parameter.detach()
        module.register_buffer("alias", alias)
    elif alias_kind == "tied":
        alias = parameter
        module.register_parameter("alias", alias)
    else:
        alias = nn.Parameter(parameter.view(2, 2)[0])
        module.register_parameter("alias", alias)

    before_parameter, before_alias = parameter.clone(), alias.clone()
    with pytest.raises(ValueError, match="shared storage"):
        perturb_float32_parameters_(module, member_id=3)
    assert torch.equal(parameter, before_parameter)
    assert torch.equal(alias, before_alias)


def test_one_ulp_moves_preserve_rng_buffers_and_optimizer_slots() -> None:
    values = torch.tensor([1.0, -1.0, 0.0, -0.0, torch.finfo(torch.float32).tiny / 2])
    module = nn.Module()
    module.register_parameter("weight", nn.Parameter(values.clone()))
    module.register_buffer("buffer", torch.tensor([4.0]))
    low_precision_buffer = torch.tensor([2.0], dtype=torch.bfloat16)
    module.register_buffer("low_precision", low_precision_buffer)
    optimizer = torch.optim.Adam(module.parameters())
    parameter = next(module.parameters())
    buffer = next(module.buffers())
    optimizer.state[parameter]["exp_avg"] = torch.tensor([5.0])
    optimizer.state[parameter]["exp_avg_sq"] = torch.tensor([6.0])
    slots = {key: value.clone() for key, value in optimizer.state[parameter].items()}
    torch_state, numpy_state, python_state = (
        torch.random.get_rng_state(),
        np.random.get_state(),
        random.getstate(),
    )
    signs = np.random.Generator(np.random.PCG64(7)).integers(
        0, 2, size=5, dtype=np.int8
    )
    targets = torch.where(torch.from_numpy(signs) == 0, -torch.inf, torch.inf)

    receipt = perturb_float32_parameters_(module, member_id=7)

    assert torch.equal(parameter, torch.nextafter(values, targets))
    assert torch.equal(buffer, torch.tensor([4.0]))
    assert torch.equal(low_precision_buffer, torch.tensor([2.0], dtype=torch.bfloat16))
    assert all(
        torch.equal(optimizer.state[parameter][key], value)
        for key, value in slots.items()
    )
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == python_state
    assert receipt.parameter_names == ("weight",) and receipt.changed_scalar_count == 5
    assert receipt.before_sha256 != receipt.after_sha256
    low_precision_buffer.add_(1)
    assert (
        _state_hash(tuple(module.named_parameters()), tuple(module.named_buffers()))
        != receipt.after_sha256
    )
    first = perturb_float32_parameters_(nn.Linear(2048, 1, bias=False), member_id=1)
    again = perturb_float32_parameters_(nn.Linear(2048, 1, bias=False), member_id=1)
    other = perturb_float32_parameters_(nn.Linear(2048, 1, bias=False), member_id=2)
    assert first.sign_sha256 == again.sign_sha256
    assert first.sign_sha256 != other.sign_sha256


def test_scalar_parameter_and_buffer_are_supported() -> None:
    module = nn.Module()
    parameter = nn.Parameter(torch.tensor(1.0))
    buffer = torch.tensor(4.0)
    module.register_parameter("scalar", parameter)
    module.register_buffer("scalar_buffer", buffer)

    receipt = perturb_float32_parameters_(module, member_id=7)

    assert parameter.ndim == buffer.ndim == 0
    assert parameter != torch.tensor(1.0)
    assert buffer == torch.tensor(4.0)
    assert receipt.before_sha256 != receipt.after_sha256

    buffer.add_(1.0)
    assert (
        _state_hash(tuple(module.named_parameters()), tuple(module.named_buffers()))
        != receipt.after_sha256
    )


@pytest.mark.parametrize("values", [[torch.finfo(torch.float32).max], [float("nan")]])
def test_invalid_parameters_are_rejected(values: list[float]) -> None:
    module = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.tensor(values))
    with pytest.raises(ValueError):
        perturb_float32_parameters_(module, member_id=1)
    module = nn.Linear(1, 1, bias=False).double()
    with pytest.raises(ValueError, match="float32"):
        perturb_float32_parameters_(module, member_id=1)
