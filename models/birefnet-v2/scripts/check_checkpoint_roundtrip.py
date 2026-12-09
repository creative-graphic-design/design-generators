"""Check that a converted checkpoint survives a Transformers save/load cycle."""

from __future__ import annotations

import argparse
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


def main() -> None:
    """Save and reload a converted model, then compare its weights exactly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("roundtrip_dir", type=Path)
    args = parser.parse_args()

    model = BiRefNetV2Model.from_pretrained(args.checkpoint_dir)
    model.save_pretrained(args.roundtrip_dir, safe_serialization=True)
    reloaded = BiRefNetV2Model.from_pretrained(args.roundtrip_dir)
    source_hash = sha256(args.checkpoint_dir / "model.safetensors")
    roundtrip_hash = sha256(args.roundtrip_dir / "model.safetensors")
    if source_hash != roundtrip_hash:
        raise ValueError(
            f"Round-trip weight mismatch: {source_hash} != {roundtrip_hash}"
        )

    parameter_count = sum(parameter.numel() for parameter in reloaded.parameters())
    print(
        {
            "model_type": reloaded.config.model_type,
            "parameter_count": parameter_count,
            "model_safetensors_sha256": source_hash,
            "roundtrip_exact": True,
        }
    )


if __name__ == "__main__":
    main()
