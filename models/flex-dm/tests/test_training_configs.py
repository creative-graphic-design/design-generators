from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

CONFIG_DIR = Path(__file__).parents[1] / "configs" / "training"
DOWNLOAD_SCRIPT = Path(__file__).parents[1] / "scripts" / "download_original_assets.py"
DATASET_CONFIGS = (
    "flex_dm_crello.yaml",
    "flex_dm_crello_imp.yaml",
    "flex_dm_crello_exp_ft.yaml",
    "flex_dm_rico.yaml",
    "flex_dm_rico_imp.yaml",
    "flex_dm_rico_exp_ft.yaml",
)
CHECKPOINT_SETTINGS = {
    "monitor": "val_total_score",
    "mode": "max",
    "save_top_k": 1,
    "save_last": False,
    "filename": "best",
    "auto_insert_metric_name": False,
}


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
        assert data["data_dir"] == f".cache/flex-dm/original/data/{dataset}/{dataset}"
        assert (
            trainer["callbacks"][0]["class_path"]
            == "flex_dm.training.callbacks.FlexDmModelCheckpoint"
        )


def test_checkpoint_settings_are_explicit_in_training_configs() -> None:
    for recipe in ("crello_imp", "crello_exp_ft", "rico_imp", "rico_exp_ft"):
        text = (CONFIG_DIR / f"flex_dm_{recipe}.yaml").read_text(encoding="utf-8")
        callback_config = yaml.safe_load(text)["trainer"]["callbacks"][0]
        assert callback_config["class_path"] == (
            "flex_dm.training.callbacks.FlexDmModelCheckpoint"
        )
        assert callback_config["init_args"] == CHECKPOINT_SETTINGS

        module_name, class_name = callback_config["class_path"].rsplit(".", 1)
        callback_class = getattr(import_module(module_name), class_name)
        callback = callback_class(**callback_config["init_args"])
        assert {
            setting: getattr(callback, setting) for setting in CHECKPOINT_SETTINGS
        } == CHECKPOINT_SETTINGS


def test_training_config_data_dirs_match_downloaded_archives(
    tmp_path: Path, monkeypatch
) -> None:
    spec = spec_from_file_location("flex_dm_download_original_assets", DOWNLOAD_SCRIPT)
    assert spec is not None and spec.loader is not None
    downloader = module_from_spec(spec)
    spec.loader.exec_module(downloader)

    archives: dict[str, bytes] = {}
    for dataset in ("crello", "rico"):
        archive_data = BytesIO()
        with ZipFile(archive_data, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr(f"{dataset}/vocabulary.json", "{}")
        archives[dataset] = archive_data.getvalue()

    monkeypatch.setattr(
        downloader,
        "ASSETS",
        {
            ("data", dataset): (f"fixture:{dataset}", len(archives[dataset]))
            for dataset in archives
        },
    )

    def write_fixture(url: str, filename: str) -> None:
        dataset = url.removeprefix("fixture:")
        Path(filename).write_bytes(archives[dataset])

    monkeypatch.setattr(downloader, "urlretrieve", write_fixture)
    output_dir = tmp_path / "original"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(DOWNLOAD_SCRIPT),
            "--output-dir",
            str(output_dir),
            "--dataset",
            "all",
            "--assets",
            "data",
        ],
    )
    downloader.main()

    config_root = Path(".cache") / "flex-dm" / "original"
    for filename in DATASET_CONFIGS:
        config = yaml.safe_load((CONFIG_DIR / filename).read_text())
        configured_data_dir = Path(config["data"]["init_args"]["data_dir"])
        downloaded_data_dir = output_dir / configured_data_dir.relative_to(config_root)
        assert (downloaded_data_dir / "vocabulary.json").is_file()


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


def test_paired_replay_options_are_available_through_lightning_cli() -> None:
    tape = ".cache/flex-dm/paired/tape.jsonl.gz"
    initializer = ".cache/flex-dm/paired/model.safetensors"
    args = [sys.executable, "-m", "traingen.lightning.cli", "fit"]
    args += ["--config", str(CONFIG_DIR / "flex_dm_rico_imp.yaml")]
    args += ["--model.init_args.paired_replay=true"]
    args += [f"--model.init_args.paired_initializer_path={initializer}"]
    args += ["--data.init_args.paired_replay=true"]
    args += [f"--data.init_args.paired_replay_tape_path={tape}"]
    args += ["--print_config"]

    result = subprocess.run(args, check=True, capture_output=True, text=True)
    resolved = yaml.safe_load(result.stdout)

    assert resolved["model"]["init_args"]["paired_replay"] is True
    assert resolved["model"]["init_args"]["paired_initializer_path"] == initializer
    assert resolved["data"]["init_args"]["paired_replay"] is True
    assert resolved["data"]["init_args"]["paired_replay_tape_path"] == tape
