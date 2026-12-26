import importlib
from pathlib import Path
import sys

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
comparison = importlib.import_module("production_loss_comparison")


@pytest.mark.parametrize("system", ("original", "package"))
def test_recipe_helpers_observe_yaml_dimension_and_built_components(
    system: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).parents[4]
    config_path = root / "models" / "lace" / "configs" / "training" / "lace_rico25.yaml"
    recipe = yaml.safe_load(config_path.read_text())["model"]["init_args"]
    learning_rate = recipe["learning_rate"]
    expected_dim = recipe["dim_transformer"]

    if system == "original":
        arguments = comparison._original_training_arguments("rico25")
        assert arguments[arguments.index("--dim_transformer") + 1] == str(expected_dim)
        monkeypatch.syspath_prepend(str(root / "vendor" / "lace"))
        from util.backbone import TransformerEncoder

        model = TransformerEncoder(
            num_layers=recipe["num_layers"],
            device="cpu",
            dim_seq=30,
            dim_transformer=recipe["dim_transformer"],
            nhead=recipe["nhead"],
            dim_feedforward=recipe["feature_dim"],
            diffusion_step=1000,
        )
    else:
        from lace.training.lightning_module import LaceTrainingModule

        module = LaceTrainingModule(**recipe)
        model = module.model

    loader = DataLoader(TensorDataset(torch.zeros((2, 1))), batch_size=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    assert comparison._model_recipe(model)["dim_transformer"] == expected_dim
    assert comparison._loader_recipe(loader)["batch_size"] == 2
    assert comparison._optimizer_recipe(optimizer)["lr"] == learning_rate


def test_loss_scoring_refuses_mismatched_measured_recipes() -> None:
    original = {"resolved_recipe": {"model": {"dim_transformer": 1024}}}
    package = {"resolved_recipe": {"model": {"dim_transformer": 512}}}

    with pytest.raises(ValueError, match="different recipes"):
        comparison.require_matching_recipes(original, package)
