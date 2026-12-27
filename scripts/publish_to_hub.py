"""Publish one model package using its declarative Hub configuration."""

import argparse
import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import NotRequired, TypedDict
from urllib.parse import urlparse
from urllib.request import urlopen

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

hub_publishing = importlib.import_module("scripts.hub_publishing")

ARCHIVE_URL_MARKER = "/archive/main.zip"
ARCHIVE_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
PINNED_ARCHIVE_URL_PATTERN = re.compile(rb"/archive/[0-9a-f]{40}\.zip")
GENERATED_ARCHIVE_PLACEHOLDER_PATTERN = re.compile(rb"/archive/!{40}\.zip")


FileContent = TypedDict("FileContent", {"content": str})


PublisherConfig = TypedDict(
    "PublisherConfig",
    {
        "repo-id": str,
        "archive-url-count": int,
        "files": dict[str, str | FileContent],
        "remove-readme-license": NotRequired[bool],
        "preserve-existing-path-prefixes": NotRequired[list[str]],
        "weights": NotRequired["WeightPublisherConfig"],
    },
)


WeightPublisherConfig = TypedDict(
    "WeightPublisherConfig",
    {
        "converter": str,
        "smoke-test": str,
        "sources": list["WeightSourceConfig"],
    },
)


WeightSourceConfig = TypedDict(
    "WeightSourceConfig",
    {
        "name": str,
        "source-url": str,
        "source-sha256": str,
        "output-directory": str,
        "output-files": list[str],
    },
)


def load_config(package_directory: Path) -> PublisherConfig:
    project = tomllib.loads((package_directory / "pyproject.toml").read_text())
    config = project["tool"]["design-generators"]["hub-publisher"]
    # The preparation of the weights does not need these two. Without this check,
    # a missing one would only stop the upload, after the merge.
    for name, table in (("repo-id", config), ("README.md", config["files"])):
        if name not in table:
            raise ValueError(f"{package_directory.name}: Hub publisher needs {name!r}")

    return config


def prepare_upload_files(
    package_directory: Path,
    config: PublisherConfig,
    revision: str,
) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for destination, spec in config["files"].items():
        if destination == "README.md":
            assert isinstance(spec, str)
            files[destination] = prepare_readme(
                (package_directory / spec).read_text(encoding="utf-8"), config, revision
            )
        elif isinstance(spec, str):
            files[destination] = (package_directory / spec).read_bytes()
        else:
            files[destination] = spec["content"].encode("utf-8")

    return files


def _package_script(package_directory: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
        raise ValueError(
            f"package entry point must be a relative Python file: {relative_path}"
        )

    script = package_directory / path
    if not script.is_file():
        raise FileNotFoundError(
            f"configured package entry point does not exist: {script}"
        )

    if not script.resolve().is_relative_to(package_directory.resolve()):
        raise ValueError("configured package entry point must stay inside its package")

    return script


def _run_package_script(
    script: Path,
    arguments: list[str],
    environment: dict[str, str],
) -> None:
    subprocess.run(
        [sys.executable, str(script), *arguments],
        check=True,
        cwd=REPOSITORY_ROOT,
        env=environment,
    )


def _log_free_disk_space(path: Path, phase: str) -> None:
    free_bytes = shutil.disk_usage(path).free
    print(f"Weight preparation disk space ({phase}, {path}): {free_bytes} bytes free")


def prepare_weight_files(
    package_directory: Path,
    config: PublisherConfig,
    prepared_directory: Path,
) -> set[str]:
    """Prepare each verified checkpoint under its exact Hub path on disk."""
    weight_config = config.get("weights")
    if weight_config is None:
        return set()

    converter = _package_script(package_directory, weight_config["converter"])
    smoke_test = _package_script(package_directory, weight_config["smoke-test"])
    sources = weight_config["sources"]
    if not sources or len({source["name"] for source in sources}) != len(sources):
        raise ValueError("weight sources must have unique names")

    all_output_files: set[str] = set()
    for source in sources:
        output_directory = Path(source["output-directory"])
        output_files = source["output-files"]
        if (
            output_directory.is_absolute()
            or ".." in output_directory.parts
            or not output_files
            or len(output_files) != len(set(output_files))
        ):
            raise ValueError(
                "weight outputs must use relative directories and unique files"
            )

        for filename in output_files:
            path = Path(filename)
            if path.is_absolute() or ".." in path.parts or filename in {"", "."}:
                raise ValueError(f"weight output path must be relative: {filename}")

            hub_filename = (output_directory / path).as_posix()
            if hub_filename in all_output_files:
                raise ValueError(f"duplicate weight output path: {hub_filename}")

            all_output_files.add(hub_filename)

        source_url = source["source-url"]
        parsed_url = urlparse(source_url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("weight source-url must be a credential-free HTTPS URL")

        if not re.fullmatch(r"[0-9a-f]{64}", source["source-sha256"]):
            raise ValueError("weight source-sha256 must be a lowercase SHA-256 digest")

    with tempfile.TemporaryDirectory(prefix="hub-weight-publish-") as directory:
        work_directory = Path(directory)
        child_environment = os.environ.copy()
        child_environment.pop("HF_TOKEN", None)
        child_environment["HF_HUB_OFFLINE"] = "1"
        child_environment["TRANSFORMERS_OFFLINE"] = "1"
        prepared_files: set[str] = set()
        _log_free_disk_space(prepared_directory, "before")

        for source in sources:
            parsed_url = urlparse(source["source-url"])
            source_name = Path(parsed_url.path).name
            checkpoint_path = work_directory / (
                source_name
                if source_name not in {"", ".", ".."}
                else "source-checkpoint"
            )
            digest = hashlib.sha256()
            with (
                urlopen(source["source-url"], timeout=60) as response,
                checkpoint_path.open("wb") as checkpoint,
            ):
                final_url = urlparse(response.geturl())
                if (
                    final_url.scheme != "https"
                    or not final_url.netloc
                    or final_url.username
                    or final_url.password
                    or final_url.fragment
                ):
                    raise RuntimeError(
                        "weight source redirected outside credential-free HTTPS"
                    )

                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    checkpoint.write(chunk)

            if digest.hexdigest() != source["source-sha256"]:
                raise RuntimeError(
                    f"downloaded weight source SHA-256 does not match {source['name']}"
                )

            model_directory = prepared_directory / source["output-directory"]
            model_directory.mkdir(parents=True, exist_ok=True)
            _run_package_script(
                converter,
                [
                    "--checkpoint",
                    source["name"],
                    "--source-checkpoint",
                    str(checkpoint_path),
                    "--output-dir",
                    str(model_directory),
                ],
                child_environment,
            )
            output_paths = list(model_directory.rglob("*"))
            if any(path.is_symlink() for path in output_paths):
                raise RuntimeError("converted weight output must not contain symlinks")

            actual_paths = {
                path.relative_to(model_directory).as_posix()
                for path in output_paths
                if path.is_file()
            }
            if actual_paths != set(source["output-files"]):
                raise RuntimeError(
                    f"converted files for {source['name']} differ from output-files: "
                    f"{sorted(actual_paths)}"
                )

            _run_package_script(
                smoke_test,
                ["--model-path", str(model_directory)],
                child_environment,
            )
            checkpoint_path.unlink()
            prepared_files.update(
                (Path(source["output-directory"]) / filename).as_posix()
                for filename in source["output-files"]
            )

        _log_free_disk_space(prepared_directory, "after")

        return prepared_files


def write_prepared_weight_files(directory: Path, files: dict[str, bytes]) -> None:
    """Persist verified artifacts for the later, secret-bearing upload step."""
    if not files:
        return

    directory.mkdir(parents=True, exist_ok=False)
    hub_publishing.write_upload_staging(
        directory,
        files,
        allow_patterns=tuple(files),
    )


def load_prepared_weight_files(
    directory: Path,
    expected_files: list[str],
) -> dict[str, Path]:
    """Read only the exact artifacts produced by the separate preparation step."""
    paths = list(directory.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise RuntimeError("prepared weight directory must not contain symlinks")

    actual_files = {
        path.relative_to(directory).as_posix() for path in paths if path.is_file()
    }
    if actual_files != set(expected_files):
        raise RuntimeError("prepared weight files differ from output-files")

    return {filename: directory / filename for filename in expected_files}


def prepare_readme(readme_text: str, config: PublisherConfig, revision: str) -> bytes:
    if config.get("remove-readme-license", False):
        if not readme_text.startswith("---\n") or "\n---\n" not in readme_text[4:]:
            raise ValueError("package README must have complete YAML frontmatter")

        frontmatter, _, body = readme_text[4:].partition("\n---\n")

        metadata_lines = frontmatter.splitlines()
        license_lines = [line for line in metadata_lines if line.startswith("license:")]
        if len(license_lines) != 1:
            raise ValueError("package README must have exactly one frontmatter license")

        metadata_lines.remove(license_lines[0])
        readme_text = "---\n" + "\n".join(metadata_lines) + "\n---\n" + body

    if readme_text.count(ARCHIVE_URL_MARKER) != config["archive-url-count"]:
        raise ValueError(
            "package README archive URL count does not match its configuration"
        )

    return readme_text.replace(
        ARCHIVE_URL_MARKER,
        f"/archive/{revision}.zip",
    ).encode("utf-8")


def files_match_published_revision(
    repository_files: set[str],
    files: dict[str, bytes],
    read_file: Callable[[str], bytes],
    comparison_template: bytes,
) -> bool:
    if not set(files).issubset(repository_files):
        return False

    for filename, expected in files.items():
        published = read_file(filename)
        if filename == "README.md":
            for match in GENERATED_ARCHIVE_PLACEHOLDER_PATTERN.finditer(
                comparison_template
            ):
                start, end = match.span()
                if not PINNED_ARCHIVE_URL_PATTERN.fullmatch(published[start:end]):
                    return False

                published = published[:start] + match.group() + published[end:]
                expected = expected[:start] + match.group() + expected[end:]

        if published != expected:
            return False

    return True


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _prepared_weight_root(weight_paths: dict[str, Path]) -> Path:
    """Find the prepared directory whose relative files match their Hub paths."""
    if not weight_paths:
        raise ValueError("at least one prepared weight file is required")

    first_filename, first_path = next(iter(weight_paths.items()))
    staging_directory = first_path
    for _ in Path(first_filename).parts:
        staging_directory = staging_directory.parent

    for filename, path in weight_paths.items():
        try:
            relative_path = path.relative_to(staging_directory).as_posix()
        except ValueError as exc:
            raise RuntimeError("prepared weight files do not share a root") from exc

        if relative_path != filename:
            raise RuntimeError("prepared weight paths differ from their Hub paths")

    return staging_directory


def publish(
    *,
    config: PublisherConfig,
    files: dict[str, bytes],
    token: str,
    revision: str,
    comparison_template: bytes,
    weight_paths: dict[str, Path] | None = None,
) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = config["repo-id"]
    weight_paths = weight_paths or {}
    overlap = set(files) & set(weight_paths)
    if overlap:
        raise ValueError(
            f"weight outputs duplicate configured Hub files: {sorted(overlap)}"
        )

    upload_files = set(files) | set(weight_paths)
    api = HfApi(token=token)
    hub_publishing.verify_hub_write_access(api, repo_id=repo_id)
    parent_commit = hub_publishing.get_parent_commit(api, repo_id=repo_id)
    repository_files = set(
        api.list_repo_files(repo_id, repo_type="model", revision=parent_commit)
    )
    prefixes = config.get("preserve-existing-path-prefixes", [])
    preserved_files = {
        prefix: {name for name in repository_files if name.startswith(prefix)}
        for prefix in prefixes
    }
    if any(not names for names in preserved_files.values()):
        raise RuntimeError("a configured Hub path prefix has no existing files")

    def read_hub_path(filename: str, file_revision: str) -> str:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            revision=file_revision,
            token=token,
        )

    def read_hub_file(filename: str, file_revision: str) -> bytes:
        return Path(read_hub_path(filename, file_revision)).read_bytes()

    if (
        files_match_published_revision(
            repository_files,
            files,
            lambda name: read_hub_file(name, parent_commit),
            comparison_template,
        )
        and set(weight_paths).issubset(repository_files)
        and all(
            _file_sha256(local_path)
            == _file_sha256(Path(read_hub_path(filename, parent_commit)))
            for filename, local_path in weight_paths.items()
        )
    ):
        print(f"Hub files already match {parent_commit}; upload skipped.")
        return

    def upload_folder(
        request: hub_publishing.HubUploadRequest,
    ) -> hub_publishing.HubCommitInfo:
        return api.upload_folder(
            repo_id=request.repo_id,
            repo_type="model",
            folder_path=request.folder_path,
            allow_patterns=list(request.allow_patterns),
            commit_message=request.commit_message,
            parent_commit=request.parent_commit,
            run_as_future=False,
        )

    if not weight_paths:
        published_revision = hub_publishing.upload_and_verify(
            api,
            repo_id=repo_id,
            files=files,
            allow_patterns=tuple(files),
            parent_commit=parent_commit,
            commit_message=f"Publish {repo_id} at {revision[:12]}",
            staging_prefix="hub-publish-",
            upload_folder=upload_folder,
            read_file=read_hub_file,
        )
    else:
        staging_directory = _prepared_weight_root(weight_paths)
        for filename, contents in files.items():
            path = staging_directory / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)

        staged_paths = list(staging_directory.rglob("*"))
        if any(path.is_symlink() for path in staged_paths):
            raise RuntimeError("Hub staging directory must not contain symlinks")

        staged_files = {
            path.relative_to(staging_directory).as_posix()
            for path in staged_paths
            if path.is_file()
        }
        if staged_files != upload_files:
            raise RuntimeError("Hub staging files differ from the declared upload set")

        commit_info = upload_folder(
            hub_publishing.HubUploadRequest(
                repo_id=repo_id,
                folder_path=str(staging_directory),
                allow_patterns=tuple(sorted(upload_files)),
                commit_message=f"Publish {repo_id} at {revision[:12]}",
                parent_commit=parent_commit,
            )
        )
        published_revision = commit_info.oid

    updated_files = set(
        api.list_repo_files(repo_id, repo_type="model", revision=published_revision)
    )
    if weight_paths:
        missing_files = upload_files - updated_files
        if missing_files:
            raise RuntimeError(
                f"Hub publication is missing files: {sorted(missing_files)}"
            )

        for filename, expected in files.items():
            if read_hub_file(filename, published_revision) != expected:
                raise RuntimeError(f"Hub read-back differs from the staged {filename}")

        for filename, expected_path in weight_paths.items():
            actual_path = Path(read_hub_path(filename, published_revision))
            if _file_sha256(expected_path) != _file_sha256(actual_path):
                raise RuntimeError(f"Hub read-back differs from the staged {filename}")

    for prefix, expected in preserved_files.items():
        actual = {name for name in updated_files if name.startswith(prefix)}
        if actual != expected:
            raise RuntimeError(
                f"Hub publication changed the existing {prefix} file set"
            )

    print(f"Published and verified {len(upload_files)} files at {published_revision}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-directory", type=Path, required=True)
    parser.add_argument("--revision", default=os.environ.get("GITHUB_SHA"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-weights", action="store_true")
    parser.add_argument("--prepared-weight-directory", type=Path)
    args = parser.parse_args(argv)
    if not args.revision or not ARCHIVE_REVISION_PATTERN.fullmatch(args.revision):
        parser.error(
            "--revision or GITHUB_SHA must be a full lowercase 40-character commit SHA"
        )

    package_directory = REPOSITORY_ROOT / args.package_directory

    hub_publishing.verify_source_revision(REPOSITORY_ROOT, args.revision)
    config = load_config(package_directory)
    files = prepare_upload_files(package_directory, config, args.revision)
    if args.dry_run:
        for filename, contents in sorted(files.items()):
            print(f"{filename}: {len(contents)} bytes")

        print(f"Hub target: {config['repo-id']}")
        if "weights" in config:
            for source in config["weights"]["sources"]:
                print(f"Weight source: {source['name']} ({source['source-sha256']})")
                print(
                    f"Weight files: {', '.join((Path(source['output-directory']) / name).as_posix() for name in source['output-files'])}"
                )

            print("Weight conversion: skipped (--dry-run)")

        print("Hub write: skipped (--dry-run)")
        return 0

    if args.prepare_weights:
        if args.prepared_weight_directory is None:
            parser.error("--prepare-weights requires --prepared-weight-directory")

        weight_config = config.get("weights")
        declared_weight_files = {
            (Path(source["output-directory"]) / filename).as_posix()
            for source in (weight_config["sources"] if weight_config else [])
            for filename in source["output-files"]
        }
        collisions = set(files) & declared_weight_files
        if collisions:
            parser.error(
                f"weight outputs duplicate configured Hub files: {sorted(collisions)}"
            )

        args.prepared_weight_directory.mkdir(parents=True, exist_ok=False)
        prepare_weight_files(package_directory, config, args.prepared_weight_directory)
        return 0

    token = os.environ.get("HF_TOKEN", "")
    if not token:
        parser.error("HF_TOKEN is required for Hub publication")

    comparison_template = prepare_upload_files(package_directory, config, "!" * 40)[
        "README.md"
    ]
    weight_config = config.get("weights")
    declared_weight_files = {
        (Path(source["output-directory"]) / filename).as_posix()
        for source in (weight_config["sources"] if weight_config else [])
        for filename in source["output-files"]
    }
    collisions = set(files) & declared_weight_files
    if collisions:
        parser.error(
            f"weight outputs duplicate configured Hub files: {sorted(collisions)}"
        )

    weight_paths = (
        load_prepared_weight_files(
            args.prepared_weight_directory,
            sorted(declared_weight_files),
        )
        if weight_config is not None and args.prepared_weight_directory is not None
        else {}
    )
    if weight_config is not None and args.prepared_weight_directory is None:
        parser.error("weight publication requires --prepared-weight-directory")

    publish(
        config=config,
        files=files,
        token=token,
        revision=args.revision,
        comparison_template=comparison_template,
        weight_paths=weight_paths,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
