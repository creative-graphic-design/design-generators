import hashlib
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from devharness.hub_publishers import HubPublisher, discover_publishers

ROOT = Path(__file__).resolve().parents[1]
publisher = SimpleNamespace(**run_path(str(ROOT / "scripts" / "publish_to_hub.py")))

REVISION = "a" * 40


class FakeResponse(BytesIO):
    def geturl(self) -> str:
        return "https://cdn.example.com/checkpoint.pt?signature=temporary"


class DiskUsage(NamedTuple):
    total: int
    used: int
    free: int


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


def test_birefnet_declares_sixteen_unique_pinned_weight_sources() -> None:
    config = publisher.load_config(ROOT / "models" / "birefnet")
    sources = config["weights"]["sources"]
    paths = [
        f"{source['output-directory']}/{filename}"
        for source in sources
        for filename in source["output-files"]
    ]

    assert len(sources) == 16
    assert len({source["name"] for source in sources}) == 16
    assert len({source["source-url"] for source in sources}) == 16
    assert len(paths) == len(set(paths))
    assert all(len(source["source-sha256"]) == 64 for source in sources)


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


def test_multiple_weight_sources_verify_and_run_package_gates_without_hub_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    package_directory = tmp_path / "model"
    scripts_directory = package_directory / "scripts"
    scripts_directory.mkdir(parents=True)
    (scripts_directory / "convert.py").write_text("# test converter\n")
    (scripts_directory / "smoke.py").write_text("# test loader\n")
    sources = {"model-a": b"public-checkpoint-a", "model-b": b"public-checkpoint-b"}
    output_name = "model.safetensors"
    calls: list[list[str]] = []
    source_paths: list[Path] = []
    disk_paths: list[Path] = []
    downloads = iter(sources.values())

    def open_source(source_url: str, *, timeout: int) -> FakeResponse:
        assert source_url.startswith("https://example.com/")
        assert timeout == 60
        if source_paths:
            assert not source_paths[-1].exists()

        return FakeResponse(next(downloads))

    def disk_usage(path: Path) -> DiskUsage:
        disk_paths.append(path)
        return DiskUsage(total=4000, used=2766, free=1234)

    def run(
        command: list[str],
        *,
        env: dict[str, str],
        **_: object,
    ) -> None:
        calls.append(command)
        assert "HF_TOKEN" not in env  # Publisher children receive no credentials.
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        if command[1].endswith("convert.py"):
            source_paths.append(Path(command[command.index("--source-checkpoint") + 1]))
            output_directory = Path(command[command.index("--output-dir") + 1])
            name = command[command.index("--checkpoint") + 1]
            (output_directory / output_name).write_bytes(f"converted-{name}".encode())
        else:
            assert source_paths[-1].is_file()

    monkeypatch.setenv("HF_TOKEN", "test-secret")
    monkeypatch.setitem(
        publisher.prepare_weight_files.__globals__,
        "urlopen",
        open_source,
    )
    monkeypatch.setattr(publisher.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(publisher.subprocess, "run", run)
    prepared_directory = tmp_path / "prepared"
    prepared_directory.mkdir()
    config = {
        "weights": {
            "converter": "scripts/convert.py",
            "smoke-test": "scripts/smoke.py",
            "sources": [
                {
                    "name": name,
                    "source-url": f"https://example.com/{name}.pt",
                    "source-sha256": hashlib.sha256(source).hexdigest(),
                    "output-directory": str(Path("checkpoints") / name),
                    "output-files": [output_name],
                }
                for name, source in sources.items()
            ],
        }
    }

    files = publisher.prepare_weight_files(
        package_directory, config, prepared_directory
    )

    assert files == {
        (Path("checkpoints") / name / output_name).as_posix() for name in sources
    }
    assert {
        name: (prepared_directory / "checkpoints" / name / output_name).read_bytes()
        for name in sources
    } == {name: f"converted-{name}".encode() for name in sources}
    assert len(calls) == 4
    assert all(call[1].endswith("smoke.py") for call in calls[1::2])
    assert len(source_paths) == len(sources)
    assert all(not path.exists() for path in source_paths)
    assert disk_paths == [prepared_directory, prepared_directory]
    assert capsys.readouterr().out.splitlines() == [
        f"Weight preparation disk space (before, {prepared_directory}): "
        "1234 bytes free",
        f"Weight preparation disk space (after, {prepared_directory}): 1234 bytes free",
    ]
    config["weights"]["sources"][0]["source-sha256"] = "0" * 64
    downloads = iter(sources.values())
    failed_directory = tmp_path / "failed"
    failed_directory.mkdir()
    with pytest.raises(RuntimeError, match="SHA-256"):
        publisher.prepare_weight_files(package_directory, config, failed_directory)

    assert len(calls) == 4


@pytest.mark.parametrize(
    "package", discover_publishers(ROOT), ids=lambda package: package.package
)
def test_every_declared_publisher_completes_a_dry_run(
    package: HubPublisher, capsys: pytest.CaptureFixture[str]
) -> None:
    config = publisher.load_config(ROOT / package.directory)
    revision = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    result = publisher.main(
        [
            "--package-directory",
            str(package.directory),
            "--revision",
            revision,
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert f"Hub target: {config['repo-id']}\n" in output
    assert ("Weight source: " in output) is package.publishes_weights
    assert "Hub write: skipped (--dry-run)\n" in output


def test_weight_source_can_write_to_the_hub_repository_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_directory = tmp_path / "model"
    package_directory.mkdir()
    (package_directory / "convert.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "output = Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "(output / 'config.json').write_text('{}')\n"
    )
    (package_directory / "smoke.py").write_text("")
    monkeypatch.setitem(
        publisher.prepare_weight_files.__globals__,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(b"checkpoint"),
    )
    prepared_directory = tmp_path / "prepared"
    prepared_directory.mkdir()
    config = {
        "weights": {
            "converter": "convert.py",
            "smoke-test": "smoke.py",
            "sources": [
                {
                    "name": "model",
                    "source-url": "https://example.com/model.pt",
                    "source-sha256": hashlib.sha256(b"checkpoint").hexdigest(),
                    "output-directory": ".",
                    "output-files": ["config.json"],
                }
            ],
        }
    }

    files = publisher.prepare_weight_files(
        package_directory, config, prepared_directory
    )

    weight_paths = publisher.load_prepared_weight_files(
        prepared_directory, sorted(files)
    )
    assert weight_paths == {"config.json": prepared_directory / "config.json"}
    assert publisher._prepared_weight_root(weight_paths) == prepared_directory


def test_prepared_weight_files_round_trip(tmp_path: Path) -> None:
    files = {"unet/model.safetensors": b"weights"}
    directory = tmp_path / "prepared"

    publisher.write_prepared_weight_files(directory, files)
    loaded = publisher.load_prepared_weight_files(directory, list(files))
    assert loaded == {filename: directory / filename for filename in files}
    assert {filename: path.read_bytes() for filename, path in loaded.items()} == files


def test_prepared_weight_root_preserves_multiple_hub_folders(
    tmp_path: Path,
) -> None:
    prepared_root = tmp_path / "prepared"
    weight_paths = {
        f"checkpoints/{checkpoint}/model.safetensors": prepared_root
        / "checkpoints"
        / checkpoint
        / "model.safetensors"
        for checkpoint in ("BiRefNet", "BiRefNet_HR")
    }

    assert publisher._prepared_weight_root(weight_paths) == prepared_root
