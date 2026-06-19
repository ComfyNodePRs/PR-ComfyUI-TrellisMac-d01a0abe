#!/usr/bin/env python3
"""
Check whether the current Python environment can run ComfyUI-TrellisMac.

Run this with the same Python that launches ComfyUI:

    /path/to/ComfyUI/.venv/bin/python custom_nodes/ComfyUI-TrellisMac/doctor.py
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "config.json"

REQUIRED_IMPORTS = [
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "safetensors",
    "PIL",
    "numpy",
    "trimesh",
    "scipy",
    "tqdm",
    "timm",
    "easydict",
    "kornia",
    "imageio",
    "cv2",
    "xatlas",
    "fast_simplification",
    "utils3d",
    "o_voxel",
]

METAL_IMPORTS = [
    "flex_gemm",
    "mtlbvh",
    "mtldiffrast",
    "cumesh",
]

GATED_MODELS = [
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "briaai/RMBG-2.0",
]


def ok(message: str) -> None:
    print(f"[OK]   {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")


def looks_like_trellis_mac(path: Path) -> bool:
    return (path / "TRELLIS.2" / "trellis2").is_dir() and (path / "stubs").is_dir()


def configured_trellis_path() -> Path | None:
    env_path = os.environ.get("TRELLIS_MAC_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if data.get("trellis_mac_path"):
            return Path(data["trellis_mac_path"]).expanduser().resolve()
    root = ROOT
    for _ in range(8):
        for rel in ("trellis-mac", "../trellis-mac", "../../trellis-mac"):
            candidate = (root / rel).resolve()
            if looks_like_trellis_mac(candidate):
                return candidate
        if root.parent == root:
            break
        root = root.parent
    return None


def check_import(name: str, required: bool = True) -> bool:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        (fail if required else warn)(f"import {name}: {exc}")
        return False
    try:
        version = getattr(module, "__version__", None)
    except Exception:
        version = None
    ok(f"import {name}" + (f" ({version})" if version else ""))
    return True


def check_huggingface() -> None:
    try:
        from huggingface_hub import HfApi, get_token
    except Exception as exc:
        fail(f"huggingface_hub import failed: {exc}")
        return

    token = get_token()
    if token:
        ok("Hugging Face token found")
    else:
        warn("No Hugging Face token found. Run: hf auth login")

    if not token:
        for model in GATED_MODELS:
            warn(f"Accept the model license before first run: https://huggingface.co/{model}")
        return

    api = HfApi()
    for model in GATED_MODELS:
        try:
            api.model_info(model, token=token)
            ok(f"Hugging Face can see {model}")
        except Exception as exc:
            warn(
                f"Could not verify access to {model}: {exc}. "
                f"Open https://huggingface.co/{model} and accept the license."
            )


def main() -> int:
    print(f"Python: {sys.executable}")
    print(f"Platform: {platform.platform()} ({platform.machine()})")
    if platform.machine() != "arm64":
        warn("This node pack targets Apple Silicon (arm64).")

    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        ok("PYTORCH_ENABLE_MPS_FALLBACK=1")
    else:
        warn("PYTORCH_ENABLE_MPS_FALLBACK is not set to 1. Set it before launching ComfyUI.")

    trellis_path = configured_trellis_path()
    if trellis_path and looks_like_trellis_mac(trellis_path):
        ok(f"trellis-mac path: {trellis_path}")
        trellis2 = trellis_path / "TRELLIS.2"
        if str(trellis2) not in sys.path:
            sys.path.insert(0, str(trellis2))
    elif trellis_path:
        fail(f"configured trellis-mac path does not look right: {trellis_path}")
    else:
        warn("No trellis-mac path configured. Set TRELLIS_MAC_PATH or run install.py.")

    failures = 0
    for name in REQUIRED_IMPORTS:
        if not check_import(name):
            failures += 1
    for name in METAL_IMPORTS:
        check_import(name, required=False)

    check_import("trellis2.pipelines.trellis2_image_to_3d", required=bool(trellis_path))
    check_huggingface()

    print()
    if failures:
        print("Doctor found missing required imports. Run install.py with ComfyUI's Python.")
        return 1
    print("Doctor finished. If Hugging Face access is accepted, ComfyUI-TrellisMac should load.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
