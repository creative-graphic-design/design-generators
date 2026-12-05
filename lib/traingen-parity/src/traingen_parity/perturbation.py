"""Explicit PyTorch adapter for reproducible one-ULP noise members."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class PerturbationReceipt:
    """Hashes and member mapping for one parameter perturbation."""

    numpy_version: str
    member_id: int
    parameter_names: tuple[str, ...]
    sign_sha256: str
    before_sha256: str
    after_sha256: str
    changed_scalar_count: int


def _state_hash(parameters: tuple[tuple[str, nn.Parameter], ...]) -> str:
    digest = hashlib.sha256()
    for name, parameter in parameters:
        value = parameter.detach().contiguous().cpu().numpy()
        digest.update(name.encode() + b"\0" + str(value.shape).encode() + b"\0")
        digest.update(value.tobytes(order="C"))

    return digest.hexdigest()


def perturb_float32_parameters_(
    module: nn.Module, *, member_id: int
) -> PerturbationReceipt:
    """Move every float32 parameter one ULP using a member-local sign stream."""
    if type(member_id) is not int or not 1 <= member_id <= 19:
        raise ValueError("member_id must be from 1 through 19")

    named = tuple(sorted(module.named_parameters(remove_duplicate=False)))
    if not named:
        raise ValueError("module must have at least one parameter")

    storage_ids: set[tuple[str, int]] = set()
    for _, parameter in named:
        if (
            parameter.dtype != torch.float32
            or not torch.isfinite(parameter).all().item()
        ):
            raise ValueError("parameters must be finite float32")

        if parameter.numel():
            storage_id = (str(parameter.device), parameter.untyped_storage().data_ptr())
            if storage_id in storage_ids:
                raise ValueError("parameters with shared storage are unsupported")

            storage_ids.add(storage_id)

    rng = np.random.Generator(np.random.PCG64(member_id))
    signs = tuple(
        rng.integers(0, 2, size=tuple(parameter.shape), dtype=np.int8)
        for _, parameter in named
    )
    for (_, parameter), sign in zip(named, signs, strict=True):
        values = parameter.detach().cpu().numpy()
        maximum = np.finfo(np.float32).max
        if np.any((values == maximum) & (sign == 1)) or np.any(
            (values == -maximum) & (sign == 0)
        ):
            raise ValueError("one-ULP perturbation would overflow to infinity")

    before_hash = _state_hash(named)
    sign_digest = hashlib.sha256()
    for (name, _), sign in zip(named, signs, strict=True):
        sign_digest.update(name.encode() + b"\0" + sign.tobytes(order="C"))

    sign_hash = sign_digest.hexdigest()
    with torch.no_grad():
        for (_, parameter), sign in zip(named, signs, strict=True):
            direction = torch.from_numpy(np.where(sign == 0, -np.inf, np.inf)).to(
                device=parameter.device, dtype=torch.float32
            )
            parameter.copy_(torch.nextafter(parameter, direction))

    return PerturbationReceipt(
        np.__version__,
        member_id,
        tuple(name for name, _ in named),
        sign_hash,
        before_hash,
        _state_hash(named),
        sum(parameter.numel() for _, parameter in named),
    )
