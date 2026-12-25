from __future__ import annotations

import json
from pathlib import Path


def model_weight_bytes(model_dir: Path) -> int:
    """Return total bytes only when a Transformers checkpoint is complete."""
    model_dir = Path(model_dir)
    if model_dir.is_file() and model_dir.suffix.lower() == ".gguf":
        return model_dir.stat().st_size if model_dir.stat().st_size > 1024**3 else 0
    if not (model_dir / "config.json").is_file():
        return 0

    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = model_dir / index_name
        if not index_path.is_file():
            continue
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        except (OSError, ValueError, TypeError):
            return 0
        shards = {str(name) for name in weight_map.values()}
        if not shards:
            return 0
        paths = [model_dir / name for name in shards]
        if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
            return 0
        return sum(path.stat().st_size for path in paths)

    for filename in ("model.safetensors", "pytorch_model.bin"):
        path = model_dir / filename
        if path.is_file() and path.stat().st_size > 0:
            return path.stat().st_size
    return 0


def find_complete_models(*bases: Path) -> list[tuple[Path, int]]:
    found: dict[Path, int] = {}
    for base in map(Path, bases):
        if not base.exists():
            continue
        for config_path in base.glob("**/config.json"):
            model_dir = config_path.parent
            if not any(token in str(model_dir).lower() for token in ("llama", "instruct")):
                continue
            size = model_weight_bytes(model_dir)
            if size > 0:
                found[model_dir] = size
        for gguf_path in base.glob("**/*.gguf"):
            size = model_weight_bytes(gguf_path)
            if size > 0:
                found[gguf_path] = size
    return sorted(found.items(), key=lambda item: (-item[1], str(item[0]).lower()))
