"""Full-run configs preserve the pinned Flex-DM training recipes."""

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parents[1] / "configs" / "training"


def test_full_run_configs_preserve_the_training_contract() -> None:
    for dataset, recipe, masking_method in (
        ("crello", "imp", "random"),
        ("crello", "exp_ft", "elem_pos_attr_img_txt"),
        ("rico", "imp", "random"),
        ("rico", "exp_ft", "elem_pos_attr"),
    ):
        path = CONFIG_DIR / f"flex_dm_{dataset}_{recipe.replace('-', '_')}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        model = config["model"]["init_args"]
        trainer = config["trainer"]
        assert (trainer["max_epochs"], trainer["check_val_every_n_epoch"]) == (500, 10)
        assert "/runs/" in trainer["default_root_dir"]
        assert trainer["default_root_dir"].endswith("/seed-${PL_GLOBAL_SEED}")
        assert (model["recipe"], model["masking_method"]) == (recipe, masking_method)
        assert model["initializer_checkpoint_path"] == (
            "${FLEX_DM_INITIALIZER_CHECKPOINT_PATH}" if recipe == "exp_ft" else None
        )
        data = config["data"]["init_args"]
        assert (data["batch_size"], data["data_dir"]) == (
            256,
            f"${{FLEX_DM_ORIGINAL_ASSET_DIR}}/data/{dataset}",
        )
        assert trainer["callbacks"][0]["class_path"] == (
            "flex_dm.training.callbacks.FlexDmCheckpoint"
        )
