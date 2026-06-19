"""
Pipeline path resolution and cached loading for the TrellisMac ComfyUI nodes.

This module is the single integration point with the trellis-mac repo.
It mirrors the setup that trellis-mac/generate.py performs before any
TRELLIS code runs:

  - configure attention/conv backends for MPS
  - sys.path.insert the TRELLIS.2 package
  - sys.path.append the stubs/ package (so o_voxel_override_convert is found)
  - load + cache the pipeline and move it to MPS

It differs from generate.py in one deliberate way: the attention/conv
backend selection. generate.py sets ATTN_BACKEND / SPARSE_ATTN_BACKEND /
SPARSE_CONV_BACKEND as environment variables before importing torch, then
imports flex_gemm to probe it. We can't rely on env-var timing here —
ComfyUI imports torch at process startup, before any custom-node code runs,
and the trellis config modules read those env vars exactly once at their
own first import. So instead we use the runtime setters that trellis
exposes (trellis2/modules/attention/config.py:set_backend,
trellis2/modules/sparse/config.py:set_attn_backend / set_conv_backend),
which mutate the live module globals that the dispatch functions read at
call time. This is robust regardless of import order.

NOTE on PYTORCH_ENABLE_MPS_FALLBACK: that one genuinely must be set before
torch's first import (torch itself consumes it at import time, not the
trellis config modules). We set it here defensively with setdefault, but
if torch is already imported the value is too late. The README documents
launching ComfyUI with PYTORCH_ENABLE_MPS_FALLBACK=1 — that's the only
reliable fix.
"""

import json
import os
import sys

# --- path resolution --------------------------------------------------------

_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")


def _looks_like_trellis_mac(path: str) -> bool:
    """True if `path` has the structure we depend on (TRELLIS.2 + stubs)."""
    return (
        os.path.isdir(os.path.join(path, "TRELLIS.2", "trellis2"))
        and os.path.isdir(os.path.join(path, "stubs"))
    )


def resolve_trellis_mac_path() -> str:
    """
    Find the trellis-mac repo root.

    Priority:
      1. TRELLIS_MAC_PATH env var.
      2. config.json next to this plugin (written by the Loader's save action).
      3. Heuristic: walk up from this file looking for a sibling trellis-mac/.
      4. Common sibling layouts near this plugin and ComfyUI.

    Raises RuntimeError if a candidate is set but doesn't look right.
    """
    candidates = []

    env_path = os.environ.get("TRELLIS_MAC_PATH")
    if env_path:
        candidates.append(("TRELLIS_MAC_PATH", env_path))

    if os.path.exists(_CONFIG_FILE):
        try:
            with open(_CONFIG_FILE) as f:
                cfg = json.load(f)
            if cfg.get("trellis_mac_path"):
                candidates.append(("config.json", cfg["trellis_mac_path"]))
        except (json.JSONDecodeError, OSError):
            pass

    # Heuristic: walk up from this plugin directory and look for nearby
    # trellis-mac clones. This covers layouts like:
    #   Code/AI/ComfyUI-TrellisMac
    #   Code/AI/trellis-mac
    # and:
    #   ComfyUI/custom_nodes/ComfyUI-TrellisMac
    #   ComfyUI/../trellis-mac
    here = os.path.dirname(os.path.abspath(__file__))
    root = here
    for _ in range(8):
        for rel in ("trellis-mac", "../trellis-mac", "../../trellis-mac"):
            candidate = os.path.abspath(os.path.join(root, rel))
            if _looks_like_trellis_mac(candidate):
                candidates.append(("heuristic", candidate))
                break
        if candidates and candidates[-1][0] == "heuristic":
            break
        parent = os.path.dirname(root)
        if parent == root:
            break
        root = parent

    for source, path in candidates:
        if os.path.isabs(path):
            path = os.path.expanduser(path)
        if _looks_like_trellis_mac(path):
            return os.path.abspath(path)
        raise RuntimeError(
            f"trellis-mac path from {source} ({path}) does not look right: "
            f"expected a directory containing TRELLIS.2/trellis2 and stubs/. "
            f"Fix it, clear TRELLIS_MAC_PATH, or edit config.json."
        )

    raise RuntimeError(
        "Could not locate trellis-mac. Set TRELLIS_MAC_PATH, enter the path "
        "in the Loader node's trellis_mac_path field, or place trellis-mac "
        "near this plugin as a sibling directory."
    )


def save_trellis_mac_path(path: str) -> None:
    """Persist a chosen trellis-mac path to config.json."""
    with open(_CONFIG_FILE, "w") as f:
        json.dump({"trellis_mac_path": os.path.expanduser(path)}, f, indent=2)


def ensure_paths() -> str:
    """
    Idempotently add TRELLIS.2 (prepend) and stubs/ (append) to sys.path,
    exactly as generate.py:33-34 does. Returns the trellis-mac root path.
    """
    root = resolve_trellis_mac_path()
    trellis2 = os.path.join(root, "TRELLIS.2")
    stubs = os.path.join(root, "stubs")

    # stubs/ is appended, not prepended, so a pip-installed o_voxel wins
    # over our package stub — but the flat o_voxel_override_convert module
    # is always discoverable because it doesn't collide. (generate.py:34)
    if trellis2 not in sys.path:
        sys.path.insert(0, trellis2)
    if stubs not in sys.path:
        sys.path.append(stubs)

    return root


def _configure_backends() -> None:
    """
    Select backends appropriate for Apple Silicon.

    Uses the runtime setters exposed by the trellis config modules rather
    than env vars, because env vars are read once at the config modules'
    first import and ComfyUI may have already triggered that import. The
    setters mutate the live globals the dispatch functions read at call
    time, so this works regardless of import order.

    Mirrors generate.py:17-28 logic: sdpa attention, flex_gemm conv with
    a graceful fallback to 'none' (the conv_none.py backend installed by
    patches/mps_compat.py) if flex_gemm can't load its metallib.
    """
    # Required by torch itself — best-effort; see module docstring.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import importlib

    # Sparse conv backend. Probe flex_gemm the same way generate.py:19-28 does.
    conv_backend = "none"
    try:
        import flex_gemm  # noqa: F401
        conv_backend = "flex_gemm"
    except (ImportError, RuntimeError):
        # ImportError: not installed (SKIP_METAL=1).
        # RuntimeError: metallib load failure (MSL 4.0 needs macOS 26+).
        pass

    # Attention backends — always sdpa on Mac (flash_attn is CUDA-only).
    try:
        from trellis2.modules.attention import config as attn_config
        attn_config = importlib.reload(attn_config)
        attn_config.set_backend("sdpa")
    except Exception:
        pass

    try:
        from trellis2.modules.sparse import config as sparse_config
        sparse_config = importlib.reload(sparse_config)
        sparse_config.set_conv_backend(conv_backend)
        sparse_config.set_attn_backend("sdpa")
    except Exception:
        pass


# --- cached pipeline --------------------------------------------------------

# Module-level cache: load the ~16GB pipeline once per process, reuse across
# runs. ComfyUI keeps nodes alive across queue runs, so this is the right
# granularity. `reload` on the Loader node clears it.
_PIPELINE_CACHE: dict = {}  # keyed by model_path


def get_pipeline(model_path: str):
    """
    Load (or return cached) Trellis2ImageTo3DPipeline on MPS.

    Mirrors generate.py:79-86.
    """
    if model_path in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[model_path]

    ensure_paths()
    _configure_backends()

    import torch
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model_path)
    pipeline.to(torch.device("mps"))

    _PIPELINE_CACHE[model_path] = pipeline
    return pipeline


def clear_cache() -> None:
    """Force the Loader to reload on next call."""
    _PIPELINE_CACHE.clear()
