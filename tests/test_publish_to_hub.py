import hashlib
import sys
from io import BytesIO
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from urllib.parse import urlunsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
publisher = SimpleNamespace(**run_path(str(ROOT / "scripts" / "publish_to_hub.py")))

REVISION = "a" * 40


class FakeResponse(BytesIO):
    def geturl(self) -> str:
        return urlunsplit(
            (
                "https",
                "cdn.example.com",
                "/checkpoint.pt",
                "signature=download-token",
                "",
            )
        )


@pytest.mark.parametrize(
    ("package", "filenames", "archive_count"),
    [
        ("collage-diffusion", "README.md pipeline.py", 2),
        (
            "structure-diffusion",
            "README.md pipeline.py modeling_structure_diffusion.py processing_structure_diffusion.py",
            1,
        ),
        ("tkg-dm", "README.md pipeline.py pipeline_tkg_dm.py", 1),
        ("sawna", "README.md pipeline.py", 2),
    ],
)
def test_declared_files_pin_archive_links_and_keep_generated_entrypoints(
    package: str, filenames: str, archive_count: int
) -> None:
    package_directory = ROOT / "models" / package
    config = publisher.load_config(package_directory)
    files = publisher.prepare_upload_files(package_directory, config, REVISION)

    assert set(files) == set(filenames.split())
    assert (
        files["README.md"].count(f"/archive/{REVISION}.zip".encode()) == archive_count
    )
    pipeline = {
        "sawna": b"from sawna import SAWNAHubPipeline\n",
        "tkg-dm": b"from .pipeline_tkg_dm import TKGDMHubPipeline\n",
    }.get(package)
    if pipeline is not None:
        assert files["pipeline.py"] == pipeline


def test_existing_files_ignore_only_generated_archive_revision_changes() -> None:
    template = b"/archive/" + b"!" * 40 + b".zip\n/archive/" + b"c" * 40 + b".zip"
    expected = template.replace(b"!" * 40, REVISION.encode())
    published = template.replace(b"!" * 40, b"b" * 40)

    assert [
        publisher.files_match_published_revision(
            {"README.md"},
            {"README.md": expected},
            lambda _, readme=readme: readme,
            template,
        )
        for readme in (published, published.replace(b"c" * 40, b"d" * 40))
    ] == [True, False]


def test_collage_preserves_source_asset_file_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = publisher.load_config(ROOT / "models" / "collage-diffusion")
    repo_files = iter([["source-assets/a"], ["source-assets/a", "source-assets/b"]])
    api = SimpleNamespace(
        auth_check=lambda **_: None,
        model_info=lambda *_args, **_: SimpleNamespace(sha=REVISION),
        list_repo_files=lambda *_args, **_: next(repo_files),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=lambda **_: api, hf_hub_download=None),
    )

    monkeypatch.setattr(
        publisher.hub_publishing, "upload_and_verify", lambda *_args, **_: REVISION
    )
    with pytest.raises(RuntimeError, match="changed the existing source-assets"):
        publisher.publish(
            config=config,
            files={"pipeline.py": b"content"},
            token="test-token",
            revision=REVISION,
            comparison_template=b"",
        )


def test_weight_files_verify_source_run_package_gates_and_strip_hub_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_directory = tmp_path / "model"
    scripts_directory = package_directory / "scripts"
    scripts_directory.mkdir(parents=True)
    (scripts_directory / "convert.py").write_text("# test converter\n")
    (scripts_directory / "smoke.py").write_text("# test loader\n")
    source = b"public-source-checkpoint"
    output_name = "model.safetensors"
    calls: list[list[str]] = []

    def run(
        command: list[str],
        *,
        env: dict[str, str],
        **_: object,
    ) -> None:
        calls.append(command)
        assert "HF_TOKEN" not in env
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        if command[1].endswith("convert.py"):
            output_directory = Path(command[command.index("--output-dir") + 1])
            (output_directory / output_name).write_bytes(b"converted-weights")

    monkeypatch.setenv("HF_TOKEN", "test-secret")
    monkeypatch.setitem(
        publisher.prepare_weight_files.__globals__,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(source),
    )
    monkeypatch.setattr(publisher.subprocess, "run", run)
    config = {
        "weights": {
            "source-url": "https://example.com/checkpoint.pt",
            "source-sha256": hashlib.sha256(source).hexdigest(),
            "converter": "scripts/convert.py",
            "output-files": [output_name],
            "smoke-test": "scripts/smoke.py",
        }
    }

    files = publisher.prepare_weight_files(package_directory, config)

    assert files == {output_name: b"converted-weights"}
    assert calls[1][1].endswith("smoke.py")
    config["weights"]["source-sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="SHA-256"):
        publisher.prepare_weight_files(package_directory, config)

    assert len(calls) == 2


def test_prepared_weight_files_round_trip(tmp_path: Path) -> None:
    files = {"unet/model.safetensors": b"weights"}
    directory = tmp_path / "prepared"

    publisher.write_prepared_weight_files(directory, files)
    assert publisher.load_prepared_weight_files(directory, list(files)) == files
