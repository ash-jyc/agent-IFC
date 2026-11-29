"""Materialize the pinned EAGLE3 draft without duplicating weights."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    snap = Path(
        snapshot_download(
            "thoughtworks/Qwen2.5-7B-Instruct-Eagle3",
            revision="ff17dda64a036cf5bd7bc56c0ab728325f1c0d0b",
            cache_dir=a.cache,
            allow_patterns=["config.json", "model.safetensors"],
        )
    )
    config = json.loads((snap / "config.json").read_text())
    config["architectures"] = ["LlamaForCausalLMEagle3"]
    # The HF draft config uses the EAGLE training schema; use the serving checkpoint's
    # explicit Qwen2.5 vocabulary and transformer dimensions from the pinned config.
    config["max_position_embeddings"] = 32768
    a.destination.mkdir(parents=True, exist_ok=True)
    (a.destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    weights = a.destination / "model.safetensors"
    if weights.exists() and weights.resolve() != (snap / weights.name).resolve():
        raise FileExistsError(weights)
    if not weights.exists():
        weights.symlink_to((snap / weights.name).resolve())


if __name__ == "__main__":
    main()
