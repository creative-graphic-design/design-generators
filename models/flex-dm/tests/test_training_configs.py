import subprocess
import sys
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parents[1] / "configs" / "training"


def test_training_configs_use_fixed_plain_paths() -> None:
    for dataset, recipe, masking in (
        ("crello", "imp", "random"),
        ("rico", "imp", "random"),
        ("crello", "exp_ft", "elem_pos_attr_img_txt"),
        ("rico", "exp_ft", "elem_pos_attr"),
    ):
        text = (CONFIG_DIR / f"flex_dm_{dataset}_{recipe}.yaml").read_text()
        assert "$" not in text
        config = yaml.safe_load(text)
        trainer = config["trainer"]
        model = config["model"]["init_args"]
        data = config["data"]["init_args"]
        initializer = (
            None
            if recipe == "imp"
            else (f".cache/flex-dm/runs/{dataset}/imp/checkpoints/best.ckpt")
        )
        assert trainer["max_epochs"] == 500
        assert trainer["check_val_every_n_epoch"] == 10
        assert trainer["default_root_dir"] == f".cache/flex-dm/runs/{dataset}/{recipe}"
        assert model["recipe"] == recipe and model["masking_method"] == masking
        assert model["initializer_checkpoint_path"] == initializer
        assert data["batch_size"] == 256
        assert data["data_dir"] == f".cache/flex-dm/original/data/{dataset}"
        assert (
            trainer["callbacks"][0]["class_path"]
            == "flex_dm.training.callbacks.FlexDmCheckpoint"
        )


def test_explicit_full_run_arguments_override_config_paths() -> None:
    root = ".cache/flex-dm/runs/crello/exp_ft/seed-1"
    initializer = ".cache/flex-dm/runs/crello/imp/checkpoints/best.ckpt"
    args = [sys.executable, "-m", "traingen.lightning.cli", "fit"]
    args += ["--config", str(CONFIG_DIR / "flex_dm_crello_exp_ft.yaml")]
    args += ["--trainer.default_root_dir", root]
    args += ["--seed_everything", "1"]
    args += ["--model.init_args.initializer_checkpoint_path", initializer]
    args += ["--print_config"]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    resolved = yaml.safe_load(result.stdout)
    assert resolved["seed_everything"] == 1
    assert resolved["trainer"]["default_root_dir"] == root
    assert resolved["model"]["init_args"]["initializer_checkpoint_path"] == initializer
