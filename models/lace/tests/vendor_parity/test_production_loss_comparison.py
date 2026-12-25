import importlib
from pathlib import Path
import sys

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
comparison = importlib.import_module("production_loss_comparison")


def test_original_training_arguments_use_yaml_dimension() -> None:
    root = Path(__file__).parents[4]
    config_path = root / "models" / "lace" / "configs" / "training" / "lace_rico25.yaml"
    config = yaml.safe_load(config_path.read_text())
    expected = str(config["model"]["init_args"]["dim_transformer"])

    arguments = comparison._original_training_arguments("rico25")

    assert arguments[arguments.index("--dim_transformer") + 1] == expected


@pytest.mark.parametrize("system", ("original", "package"))
def test_recipe_helpers_observe_built_components(
    system: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).parents[4]
    config_path = root / "models" / "lace" / "configs" / "training" / "lace_rico25.yaml"
    recipe = yaml.safe_load(config_path.read_text())["model"]["init_args"]
    learning_rate = recipe["learning_rate"]
    expected_dim = recipe["dim_transformer"]

    if system == "original":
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
