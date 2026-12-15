"""Platform compatibility and hardware diagnostics for Stable Audio Lab.

Keep module import lightweight (no torch/transformers/stable_audio_3 imports at
import time) so CLI helps, diagnostics, and MCP servers start quickly and stay
small while idle.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
import warnings

_INITIALIZED = False
_FLEX_FALLBACK_CHECKED = False


def setup_environment() -> None:
    """Apply stdlib-only environment settings, warning filters, and console fixes."""
    global _INITIALIZED
    if _INITIALIZED:
        return

    try:
        faulthandler.enable()
    except Exception:
        pass

    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*weight_norm.*")
    warnings.filterwarnings("ignore", message=".*flop counting.*")
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)

    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if stream and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass

    _INITIALIZED = True


def configure_transformers() -> None:
    """Silence third-party transformers progress bars right before model loading."""
    try:
        import transformers.utils.logging as _tl

        _tl.disable_progress_bar()
    except Exception:
        pass


def enable_flex_attention_fallback() -> None:
    """Disable compiled flex attention when Triton is unavailable (Windows/CPU torch).

    Upstream stable-audio-3 compiles flex_attention via torch.compile, which can
    crash on Windows without Triton. Doing this check lazily at model-load time
    avoids importing stable_audio_3/transformers at package import time.
    """
    global _FLEX_FALLBACK_CHECKED
    if _FLEX_FALLBACK_CHECKED:
        return
    _FLEX_FALLBACK_CHECKED = True

    from contextlib import redirect_stderr, redirect_stdout

    with (
        open(os.devnull, "w") as devnull,
        redirect_stdout(devnull),
        redirect_stderr(devnull),
    ):
        try:
            import triton  # noqa: F401
        except ImportError:
            try:
                import stable_audio_3.models.transformer as _sat

                _sat.flex_attention_compiled = None
            except Exception:
                pass
        except Exception:
            pass


def get_device_info() -> str:
    """Return a concise hardware diagnostic summary."""
    import torch

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        cuda = torch.version.cuda
        return f"Hardware: {gpu} ({vram_gb:.1f} GB VRAM) | PyTorch: {torch.__version__} (CUDA {cuda})"
    return f"Hardware: CPU Only | PyTorch: {torch.__version__}"
