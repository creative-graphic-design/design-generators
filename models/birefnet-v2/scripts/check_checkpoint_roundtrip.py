"""Check that a converted checkpoint survives a Transformers save/load cycle."""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path

from birefnet_v2 import BiRefNetV2Model


def sha256(path: Path) -> str:
    """Return a file digest for a serialized model shard."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def serialized_weight_hash(directory: Path) -> str:
    """Return the digest of the single unsharded model weight file."""
    weight_file = directory / "model.safetensors"
    if not weight_file.is_file():
        raise FileNotFoundError(f"Model safetensors file not found: {weight_file}")

    return sha256(weight_file)


def run_roundtrip(
    checkpoint_dir: Path, roundtrip_dir: Path
) -> dict[str, int | str | bool]:
    """Save and reload sequentially so only one large model is resident."""
    source_hash = serialized_weight_hash(checkpoint_dir)
    model = BiRefNetV2Model.from_pretrained(checkpoint_dir)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model.save_pretrained(roundtrip_dir, safe_serialization=True)
    del model
    gc.collect()

    reloaded = BiRefNetV2Model.from_pretrained(roundtrip_dir)
    model_type = reloaded.config.model_type
    roundtrip_hash = serialized_weight_hash(roundtrip_dir)
    if source_hash != roundtrip_hash:
        raise ValueError(
            f"Round-trip weight mismatch: {source_hash} != {roundtrip_hash}"
        )
    del reloaded
    gc.collect()

    return {
        "model_type": model_type,
        "parameter_count": parameter_count,
        "model_safetensors_sha256": source_hash,
        "roundtrip_exact": True,
    }


def main() -> None:
    """Save and reload a converted model, then compare its weights exactly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("roundtrip_dir", type=Path)
    args = parser.parse_args()

    print(run_roundtrip(args.checkpoint_dir, args.roundtrip_dir))


if __name__ == "__main__":
    main()
