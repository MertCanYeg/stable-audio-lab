"""Stable Audio Lab core package with lazy public exports."""

from __future__ import annotations

import importlib
from typing import Any

from core.compat import get_device_info, setup_environment

# Initialize lightweight environment settings (no torch/transformers imports).
setup_environment()

_LAZY_EXPORTS: dict[str, str] = {
    # Exceptions
    "StableAudioError": "core.exceptions",
    "ModelNotFoundError": "core.exceptions",
    "ModelDownloadError": "core.exceptions",
    "GenerationError": "core.exceptions",
    "GenerationCancelledError": "core.exceptions",
    # Registry
    "MODELS": "core.registry",
    "ModelSpec": "core.registry",
    "get_model_spec": "core.registry",
    # Storage
    "MODEL_FILES": "core.storage",
    "CacheStatus": "core.storage",
    "check_model_cache": "core.storage",
    "is_model_cached": "core.storage",
    "download_model": "core.storage",
    "ensure_model_ready": "core.storage",
    # Outputs / history (lightweight)
    "DEFAULT_OUTPUT_DIR": "core.outputs",
    "apply_post_processing": "core.engine",
    "build_output_path": "core.outputs",
    "delete_output_file": "core.outputs",
    "list_recent_outputs": "core.outputs",
    "parse_cfg_sweep": "core.engine",
    "read_wav_metadata": "core.outputs",
    "slugify": "core.outputs",
    "validate_cfg_sweep": "core.engine",
    # Engine
    "GenerationConfig": "core.engine",
    "GenerationResult": "core.engine",
    "generate_audio": "core.engine",
    "get_loaded_model_name": "core.engine",
    "load_model": "core.engine",
    "preload_model": "core.engine",
    "unload_model": "core.engine",
}

__all__ = [
    # Compat & Diagnostics
    "setup_environment",
    "get_device_info",
    # Exceptions
    "StableAudioError",
    "ModelNotFoundError",
    "ModelDownloadError",
    "GenerationError",
    "GenerationCancelledError",
    # Registry
    "MODELS",
    "ModelSpec",
    "get_model_spec",
    # Storage
    "MODEL_FILES",
    "CacheStatus",
    "check_model_cache",
    "is_model_cached",
    "download_model",
    "ensure_model_ready",
    # Outputs
    "DEFAULT_OUTPUT_DIR",
    "build_output_path",
    "delete_output_file",
    "list_recent_outputs",
    "read_wav_metadata",
    "slugify",
    # Engine
    "GenerationConfig",
    "GenerationResult",
    "apply_post_processing",
    "get_loaded_model_name",
    "load_model",
    "preload_model",
    "unload_model",
    "generate_audio",
    "parse_cfg_sweep",
    "validate_cfg_sweep",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
