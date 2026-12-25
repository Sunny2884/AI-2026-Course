from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from literature_agent.model_discovery import find_complete_models, model_weight_bytes

PROFILES = {
    "web": {"httpx": "httpx", "yaml": "PyYAML"},
    "demo": {
        "httpx": "httpx", "yaml": "PyYAML", "mcp": "mcp", "fitz": "PyMuPDF",
        "pymupdf4llm": "pymupdf4llm", "docx": "python-docx", "torch": "torch",
        "transformers": "transformers", "sentence_transformers": "sentence-transformers",
        "fastapi": "fastapi", "uvicorn": "uvicorn", "accelerate": "accelerate",
    },
}
PROFILES["offline"] = {**PROFILES["demo"], "datasets": "datasets", "numpy": "numpy"}


def check_modules(profile: str) -> dict:
    result = {}
    for module, package in PROFILES[profile].items():
        try:
            imported = importlib.import_module(module)
            version = getattr(imported, "__version__", "installed")
            result[package] = {"ok": True, "version": str(version)}
        except Exception as exc:
            result[package] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_resources() -> dict:
    manifest_path = ROOT / "data/manifests/resources.json"
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = {}
    for name, specification in expected.items():
        path = ROOT / specification["path"]
        exists = path.is_file()
        actual_hash = sha256_file(path) if exists else None
        expected_hash = specification.get("sha256")
        result[name] = {
            "ok": exists and (not expected_hash or actual_hash == expected_hash),
            "path": str(path),
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": actual_hash,
            "expected_sha256": expected_hash,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify an independent Literature Agent environment")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="demo")
    args = parser.parse_args()
    modules = check_modules(args.profile)
    resources = {}
    if args.profile == "offline":
        resources = check_resources()
    python_supported = sys.version_info[:2] in {(3, 10), (3, 11)}
    configured_model = os.getenv("LLAMA_MODEL_PATH") or os.getenv("LIT_AGENT_LLAMA_MODEL")
    complete_models = []
    if configured_model and model_weight_bytes(Path(configured_model)) > 0:
        complete_models.append((Path(configured_model), model_weight_bytes(Path(configured_model))))
    seen = {str(path.resolve()) for path, _ in complete_models}
    for path, size in find_complete_models(ROOT / "models", Path("/data"), Path.home() / ".cache/huggingface/hub"):
        if str(path.resolve()) not in seen:
            complete_models.append((path, size))
            seen.add(str(path.resolve()))

    output = {
        "profile": args.profile,
        "project_root": str(ROOT),
        "python": {"executable": sys.executable, "version": platform.python_version(),
                   "recommended": "3.10.x", "ok": python_supported},
        "modules": modules,
        "resources": resources,
        "model": {
            "LLAMA_MODEL_PATH": configured_model,
            "complete_models": [
                {"path": str(path), "weight_bytes": size} for path, size in complete_models
            ],
            "selected_path": str(complete_models[0][0]) if complete_models else None,
            "base_url": os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:8080/v1"),
            "note": "模型路径或兼容服务须在真实 Baseline/Optimized Demo 前配置。",
        },
    }
    try:
        import torch
        output["gpu"] = {"available": torch.cuda.is_available(),
                         "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                         "memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
                         if torch.cuda.is_available() else None}
    except Exception as exc:
        output["gpu"] = {"available": False, "error": str(exc)}
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if python_supported and all(item["ok"] for item in modules.values()) \
        and all(item["ok"] for item in resources.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
