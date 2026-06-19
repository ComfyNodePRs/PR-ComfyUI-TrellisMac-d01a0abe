"""
macOS GPU watchdog detection for TRELLIS.2 on Apple Silicon.

On Metal, a long-running dispatch in the SLat decoder can trip the
WindowServer GPU watchdog, which kills the command buffer and leaves
tensors empty/zero-sized. The resulting Metal error is printed to
stderr but does NOT raise a Python exception, so execution continues
with corrupt data and crashes downstream with confusing errors.

This module exposes the known crash signatures and a help message,
lifted verbatim from trellis-mac/generate.py:98-152. Centralizing it
lets both the Generate and Export nodes surface the real root cause.
"""

# Exception messages that indicate the decoder produced an empty mesh
# due to watchdog interference (generate.py:135-138).
WATCHDOG_SIGNATURES = (
    "non-zero size",            # IndexError: max() ... Expected reduction dim 0 to have non-zero size
    "BVH needs at least 8 triangles",  # AssertionError from o_voxel.postprocess.to_glb
)


def is_watchdog_error(exc: BaseException) -> bool:
    """True if `exc` looks like the known watchdog-corruption signature."""
    msg = str(exc)
    return any(sig in msg for sig in WATCHDOG_SIGNATURES)


def watchdog_help_message() -> str:
    """
    Return the actionable help text for a watchdog kill.

    Verbatim from trellis-mac/generate.py:98-117.
    """
    return (
        "\nERROR: The decoder produced an empty mesh.\n"
        "On Apple Silicon this is almost always the macOS GPU watchdog\n"
        "killing a long-running Metal kernel in the SLat decoder. The Metal\n"
        "error prints to stderr above (look for\n"
        "'kIOGPUCommandBufferCallbackErrorImpactingInteractivity') but does\n"
        "not raise a Python exception, so execution continues with empty\n"
        "tensors and crashes downstream.\n"
        "\n"
        "Workarounds, cheapest first:\n"
        "  1. Run headless — close the lid / unplug external displays and\n"
        "     re-run over SSH. The watchdog tightens with WindowServer load.\n"
        "  2. MTL_CAPTURE_ENABLED=1 python generate.py ...   (extends the\n"
        "     watchdog timeout as a side effect of Metal-debugger mode)\n"
        "  3. SPARSE_CONV_BACKEND=none python generate.py ... (slower path,\n"
        "     may not help if a single dispatch is the offender)\n"
        "\n"
        "Tracking issue: https://github.com/shivampkumar/trellis-mac/issues\n"
    )
