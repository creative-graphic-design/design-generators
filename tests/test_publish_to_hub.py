import hashlib
from io import BytesIO
from pathlib import Path
import sys
from subprocess import CompletedProcess
from types import SimpleNamespace
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]
publisher = SimpleNamespace(**run_path(str(ROOT / "scripts" / "publish_to_hub.py")))

REVISION = "a" * 40


class FakeResponse(BytesIO):
    def geturl(self) -> str:
        return "https://example.com/checkpoint.pt"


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
            lambda _: readme,
            template,
        )
        for readme in (published, published.replace(b"c" * 40, b"d" * 40))
    ] == [True, False]


def test_existing_weight_file_bytes_are_compared_for_noop_upload() -> None:
    weights = {"unet/model.safetensors": b"converted-weights"}

    assert publisher.files_match_published_revision(
        set(weights),
        weights,
        lambda _: b"converted-weights",
        b"",
    )
    assert not publisher.files_match_published_revision(
        set(weights),
        weights,
        lambda _: b"older-weights",
        b"",
    )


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
        check: bool,
        cwd: Path,
        env: dict[str, str],
    ) -> CompletedProcess[bytes]:
        assert check is True
        assert cwd == ROOT
        calls.append(command)
        assert "HF_TOKEN" not in env
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        if command[1].endswith("convert.py"):
            output_directory = Path(command[command.index("--output-dir") + 1])
            (output_directory / output_name).write_bytes(b"converted-weights")

        return CompletedProcess(command, 0, b"")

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
    assert len(calls) == 2
    assert calls[1][1].endswith("smoke.py")


def test_weight_files_reject_source_checksum_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripts_directory = tmp_path / "scripts"
    scripts_directory.mkdir()
    (scripts_directory / "convert.py").write_text("# test converter\n")
    (scripts_directory / "smoke.py").write_text("# test loader\n")
    monkeypatch.setitem(
        publisher.prepare_weight_files.__globals__,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(b"source"),
    )
    monkeypatch.setattr(
        publisher.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail(
            "converter must not run on checksum mismatch"
        ),
    )
    config = {
        "weights": {
            "source-url": "https://example.com/checkpoint.pt",
            "source-sha256": "0" * 64,
            "converter": "scripts/convert.py",
            "output-files": ["model.safetensors"],
            "smoke-test": "scripts/smoke.py",
        }
    }

    with pytest.raises(RuntimeError, match="SHA-256"):
        publisher.prepare_weight_files(tmp_path, config)
