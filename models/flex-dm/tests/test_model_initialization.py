"""Check fresh Flex-DM parameters against the original Keras distributions."""

from __future__ import annotations

import math

import torch
from torch import nn

from flex_dm import FlexDmForMaskedDocumentModeling
from flex_dm.testing import tiny_config


def test_dense_kernels_match_glorot_uniform() -> None:
    """Dense kernels use Keras Glorot bounds and sample statistics."""
    torch.manual_seed(2026)
    model = FlexDmForMaskedDocumentModeling(tiny_config())
    layers = [module for module in model.modules() if isinstance(module, nn.Linear)]
    normalized = []

    for layer in layers:
        bound = math.sqrt(6 / (layer.in_features + layer.out_features))
        assert layer.weight.abs().max().item() <= bound
        normalized.append(layer.weight.detach().flatten() / bound)

    values = torch.cat(normalized)
    sample_count = values.numel()
    mean_tolerance = 5 / math.sqrt(3 * sample_count)
    std_tolerance = 5 / math.sqrt(15 * sample_count)
    assert abs(values.mean().item()) <= mean_tolerance
    assert abs(values.std(correction=0).item() - 1 / math.sqrt(3)) <= std_tolerance


def test_dense_biases_match_keras_zeros() -> None:
    """Dense biases use Keras's zero initializer."""
    model = FlexDmForMaskedDocumentModeling(tiny_config())
    biases = [
        module.bias
        for module in model.modules()
        if isinstance(module, nn.Linear) and module.bias is not None
    ]

    assert biases
    assert all(torch.count_nonzero(bias).item() == 0 for bias in biases)


def test_embeddings_match_keras_uniform() -> None:
    """Embedding tables use Keras's uniform interval and sample statistics."""
    torch.manual_seed(2026)
    model = FlexDmForMaskedDocumentModeling(tiny_config())
    tables = [
        module.weight.detach().flatten()
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    ]
    values = torch.cat(tables)
    sample_count = values.numel()
    mean_tolerance = 5 * 0.05 / math.sqrt(3 * sample_count)
    std_tolerance = 5 * 0.05 / math.sqrt(15 * sample_count)

    assert values.min().item() >= -0.05
    assert values.max().item() <= 0.05
    assert abs(values.mean().item()) <= mean_tolerance
    assert abs(values.std(correction=0).item() - 0.05 / math.sqrt(3)) <= std_tolerance


def test_layer_norm_parameters_match_keras_defaults() -> None:
    """Layer normalization keeps unit scale and zero offset."""
    model = FlexDmForMaskedDocumentModeling(tiny_config())
    layers = [module for module in model.modules() if isinstance(module, nn.LayerNorm)]

    assert layers
    assert all(
        torch.equal(layer.weight, torch.ones_like(layer.weight)) for layer in layers
    )
    assert all(
        torch.equal(layer.bias, torch.zeros_like(layer.bias)) for layer in layers
    )
