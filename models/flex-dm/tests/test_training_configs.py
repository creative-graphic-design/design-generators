from pathlib import Path

from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).parents[1] / "configs" / "training"


def test_training_configs(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FLEX_DM_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("FLEX_DM_ORIGINAL_ASSET_DIR", str(tmp_path))
    monkeypatch.setenv("FLEX_DM_INITIALIZER_CHECKPOINT_PATH", "x")

    for dataset, recipe, masking_method in (
        ("crello", "imp", "random"),
        ("rico", "imp", "random"),
        ("crello", "exp_ft", "elem_pos_attr_img_txt"),
        ("rico", "exp_ft", "elem_pos_attr"),
    ):
        cfg = OmegaConf.load(CONFIG_DIR / f"flex_dm_{dataset}_{recipe}.yaml")
        root = OmegaConf.to_container(cfg.trainer, resolve=False)["default_root_dir"]
        trainer, model, dm = cfg.trainer, cfg.model.init_args, cfg.data.init_args
        assert (trainer.max_epochs, trainer.check_val_every_n_epoch) == (500, 10)
        assert trainer.default_root_dir == str(tmp_path / dataset / recipe / "seed-0")
        assert ".cache/flex-dm/runs" in root
        assert root.endswith(f"/{dataset}/{recipe}/seed-${{..seed_everything}}")
        assert (model.recipe, model.masking_method) == (recipe, masking_method)
        assert model.initializer_checkpoint_path == {"imp": None, "exp_ft": "x"}[recipe]
        assert (dm.batch_size, dm.data_dir) == (256, str(tmp_path / "data" / dataset))
        callback = trainer.callbacks[0]
        assert callback.class_path == "flex_dm.training.callbacks.FlexDmCheckpoint"
