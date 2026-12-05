import random

import numpy as np
import pytest
import torch
from torch import nn

from traingen_parity.perturbation import perturb_float32_parameters_


def test_one_ulp_moves_preserve_rng_buffers_and_optimizer_slots() -> None:
    values = torch.tensor([1.0, -1.0, 0.0, -0.0, torch.finfo(torch.float32).tiny / 2])
    module = nn.Module()
    module.register_parameter("weight", nn.Parameter(values.clone()))
    module.register_buffer("buffer", torch.tensor([4.0]))
    optimizer = torch.optim.Adam(module.parameters())
    optimizer.state[module.weight]["exp_avg"] = torch.tensor([5.0])
    optimizer.state[module.weight]["exp_avg_sq"] = torch.tensor([6.0])
    slots = {
        key: value.clone() for key, value in optimizer.state[module.weight].items()
    }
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

    assert torch.equal(module.weight, torch.nextafter(values, targets))
    assert torch.equal(module.buffer, torch.tensor([4.0]))
    assert all(
        torch.equal(optimizer.state[module.weight][key], value)
        for key, value in slots.items()
    )
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    numpy_after = np.random.get_state()
    assert (
        np.array_equal(numpy_after[1], numpy_state[1])
        and numpy_after[2:] == numpy_state[2:]
    )
    assert random.getstate() == python_state
    assert receipt.parameter_names == ("weight",) and receipt.changed_scalar_count == 5
    assert receipt.before_sha256 != receipt.after_sha256
    first = perturb_float32_parameters_(nn.Linear(2048, 1, bias=False), member_id=1)
    again = perturb_float32_parameters_(nn.Linear(2048, 1, bias=False), member_id=1)
    other = perturb_float32_parameters_(nn.Linear(2048, 1, bias=False), member_id=2)
    assert first.sign_sha256 == again.sign_sha256
    assert first.sign_sha256 != other.sign_sha256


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

    tied = nn.Module()
    parameter = nn.Parameter(torch.ones(4))
    tied.register_parameter("a", parameter)
    tied.register_parameter("b", parameter)
    with pytest.raises(ValueError, match="shared storage"):
        perturb_float32_parameters_(tied, member_id=1)
