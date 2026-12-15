#!/usr/bin/env python3
"""MCP server exposing Stable Audio generation to local agents."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# Keep these imports lightweight so MCP handshakes are fast and idle servers do
# not load torch/transformers. The inference engine is imported on first use.
from core.exceptions import StableAudioError  # noqa: E402
from core.outputs import list_recent_outputs  # noqa: E402
from core.registry import MODELS  # noqa: E402
from core.storage import check_model_cache  # noqa: E402

ModelName = Literal["small-music", "small-sfx", "medium"]
DEFAULT_SFX_NEGATIVE_PROMPT = "music, melody, singing, speech, vocals"
SFX_PROMPT_PREFIX = "TrackType: SFX, "

_MODEL_GUIDANCE = {
    "small-music": "Fast music generation and drafts (up to 120s). Not intended for sound effects.",
    "small-sfx": "Fast, lightweight SFX draft model (up to 120s). For best SFX quality prefer medium.",
    "medium": (
        "Flagship unified model recommended for both music and sound effects "
        "(best quality, up to 380s). Use with prompts beginning 'TrackType: SFX, ' for SFX."
    ),
}

mcp = MCPServer("stable-audio-lab", version="0.1.0")


def _resolve_user_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _ensure_sfx_prefix(prompt: str) -> str:
    stripped = prompt.strip()
    if stripped.lower().startswith("tracktype:"):
        return stripped
    return f"{SFX_PROMPT_PREFIX}{stripped}"


def _run_generation(config) -> dict[str, Any]:
    from core.engine import generate_audio

    try:
        # MCP stdio uses stdout for protocol messages; preserve engine logs on stderr.
        with contextlib.redirect_stdout(sys.stderr):
            result = generate_audio(config=config)
    except StableAudioError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:
        raise ToolError(f"Audio generation failed: {exc}") from exc

    output_path = Path(result.output_path).resolve()
    actual_duration = float(result.duration)
    sample_rate = 0
    channels = 0
    subtype = ""
    file_size_bytes = 0
    try:
        import soundfile as sf

        info = sf.info(str(output_path))
        actual_duration = round(float(info.duration), 3)
        sample_rate = int(info.samplerate)
        channels = int(info.channels)
        subtype = str(info.subtype)
        file_size_bytes = output_path.stat().st_size
    except Exception:
        pass

    return {
        "ok": True,
        "output_path": str(output_path),
        "status_message": result.status_message,
        "model": config.model_name,
        "duration": actual_duration,
        "requested_duration": float(config.duration),
        "elapsed": result.elapsed,
        "speed": result.speed,
        "seed": result.seed,
        "sample_rate": sample_rate,
        "channels": channels,
        "subtype": subtype,
        "file_size_bytes": file_size_bytes,
    }


@mcp.tool()
def generate_audio_tool(
    prompt: Annotated[
        str,
        Field(
            description=(
                "Text description of the audio to generate. For sound effects, prefix with "
                "'TrackType: SFX, ' and describe the sound, environment, and motion/timing."
            )
        ),
    ],
    model: Annotated[
        ModelName,
        Field(
            description=(
                "Model variant. Default is 'small-music'. For sound effects prefer 'medium' "
                "(flagship quality, unified music+SFX) or use generate_sfx_tool. 'small-sfx' is a "
                "lighter/faster draft model. Always pass model explicitly for SFX."
            )
        ),
    ] = "small-music",
    negative_prompt: Annotated[
        str | None,
        Field(
            description=(
                "Optional qualities to avoid. For SFX, try 'music, melody, singing, speech, vocals'. "
                "For music, try 'vocals, speech, distortion, low quality, background noise'."
            )
        ),
    ] = None,
    duration: Annotated[
        float,
        Field(
            gt=0,
            description=(
                "Output duration in seconds. Limits: small-music/small-sfx up to 120s, "
                "medium up to 380s."
            ),
        ),
    ] = 15.0,
    steps: Annotated[
        int,
        Field(
            ge=1,
            description="Diffusion sampling steps; 8 is optimal for post-trained models.",
        ),
    ] = 8,
    cfg_scale: Annotated[
        float,
        Field(
            ge=0, description="Classifier-free guidance scale; 1.0 is a good default."
        ),
    ] = 1.0,
    seed: Annotated[
        int,
        Field(
            description="Seed for reproducibility; -1 picks a random seed (logged and returned)."
        ),
    ] = -1,
    output: Annotated[
        str | None,
        Field(
            description=(
                "Optional WAV output path (absolute recommended; relative paths resolve from the "
                "project root). Defaults to the project's outputs/ directory. output_path in the "
                "result is always absolute."
            )
        ),
    ] = None,
    embed_metadata: Annotated[
        bool,
        Field(
            description="Embed generation metadata (JSON) inside the WAV comment chunk."
        ),
    ] = True,
    init_audio: Annotated[
        str | None,
        Field(
            description=(
                "Optional source audio path for Audio-to-Audio remix. Do not combine with "
                "inpaint_audio in the same call."
            )
        ),
    ] = None,
    init_noise_level: Annotated[
        float,
        Field(
            gt=0,
            le=1,
            description="Remix noise strength in (0, 1]; lower preserves more of the source.",
        ),
    ] = 0.5,
    inpaint_audio: Annotated[
        str | None,
        Field(
            description="Optional source audio path for inpainting. Requires inpaint_start and inpaint_end."
        ),
    ] = None,
    inpaint_start: Annotated[
        float | None,
        Field(description="Inpaint region start time in seconds."),
    ] = None,
    inpaint_end: Annotated[
        float | None,
        Field(
            description="Inpaint region end time in seconds (must be > inpaint_start and <= duration)."
        ),
    ] = None,
    normalize_audio: Annotated[
        bool,
        Field(description="Peak-normalize output WAV to -1.0 dBFS."),
    ] = False,
    fade_out_seconds: Annotated[
        float,
        Field(
            ge=0, description="Apply a raised-cosine fade-out over the last N seconds."
        ),
    ] = 0.0,
) -> dict[str, Any]:
    """Generate music or sound effects (text, remix, or inpainting) and return WAV metadata.

    Model selection: for sound effects, prefer model='medium' with a prompt starting
    'TrackType: SFX, ' (flagship unified model, best SFX quality; up to 380s). 'small-sfx'
    is a faster/lighter alternative for drafts. For music, use 'medium' or 'small-music'.
    The default model is 'small-music', so always pass model explicitly for SFX.

    Returns ok, absolute output_path, status_message, model, actual duration,
    requested_duration, elapsed, speed, seed, sample_rate, channels, subtype, file_size_bytes.
    On failure the tool returns an MCP error with the underlying message.
    """
    from core.engine import GenerationConfig

    config = GenerationConfig(
        model_name=model,
        prompt=prompt,
        negative_prompt=negative_prompt,
        duration=duration,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        output_path=_resolve_user_path(output),
        embed_metadata=embed_metadata,
        init_audio_path=_resolve_user_path(init_audio),
        init_noise_level=init_noise_level,
        inpaint_audio_path=_resolve_user_path(inpaint_audio),
        inpaint_start=inpaint_start,
        inpaint_end=inpaint_end,
        normalize_audio=normalize_audio,
        fade_out_seconds=fade_out_seconds,
    )
    return _run_generation(config)


@mcp.tool()
def generate_sfx_tool(
    prompt: Annotated[
        str,
        Field(
            description=(
                "Description of the sound effect, including source, environment, and motion/timing "
                "(e.g. 'heavy sword clash with metallic ring and short echo'). The 'TrackType: SFX, ' "
                "prefix is added automatically if missing."
            )
        ),
    ],
    duration: Annotated[
        float,
        Field(
            gt=0,
            le=380,
            description="Output duration in seconds (medium supports up to 380s; 1-10s typical for SFX).",
        ),
    ] = 5.0,
    negative_prompt: Annotated[
        str | None,
        Field(
            description=(
                "Optional qualities to avoid. When omitted, suppresses 'music, melody, singing, "
                "speech, vocals'. Pass an empty string to disable."
            )
        ),
    ] = None,
    steps: Annotated[
        int,
        Field(
            ge=1,
            description="Diffusion sampling steps; 8 is optimal for post-trained models.",
        ),
    ] = 8,
    cfg_scale: Annotated[
        float,
        Field(
            ge=0, description="Classifier-free guidance scale; 1.0 is a good default."
        ),
    ] = 1.0,
    seed: Annotated[
        int,
        Field(
            description="Seed for reproducibility; -1 picks a random seed (logged and returned)."
        ),
    ] = -1,
    output: Annotated[
        str | None,
        Field(
            description=(
                "Optional WAV output path (absolute recommended; relative paths resolve from the "
                "project root). Defaults to the project's outputs/ directory."
            )
        ),
    ] = None,
    embed_metadata: Annotated[
        bool,
        Field(
            description="Embed generation metadata (JSON) inside the WAV comment chunk."
        ),
    ] = True,
    normalize_audio: Annotated[
        bool,
        Field(description="Peak-normalize output WAV to -1.0 dBFS."),
    ] = False,
    fade_out_seconds: Annotated[
        float,
        Field(
            ge=0, description="Apply a raised-cosine fade-out over the last N seconds."
        ),
    ] = 0.0,
) -> dict[str, Any]:
    """Generate a high-quality sound effect using the flagship 'medium' model.

    Recommended for game SFX (weapons, footsteps, impacts, UI, ambience). Automatically
    uses model='medium' and prefixes the prompt with 'TrackType: SFX, ' when needed.
    For long music tracks use generate_audio_tool with model='medium'. Returns the same
    metadata fields as generate_audio_tool (including absolute output_path and actual duration).
    """
    from core.engine import GenerationConfig

    config = GenerationConfig(
        model_name="medium",
        prompt=_ensure_sfx_prefix(prompt),
        negative_prompt=(
            DEFAULT_SFX_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        ),
        duration=duration,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        output_path=_resolve_user_path(output),
        embed_metadata=embed_metadata,
        normalize_audio=normalize_audio,
        fade_out_seconds=fade_out_seconds,
    )
    return _run_generation(config)


@mcp.tool()
def list_models_tool() -> dict[str, Any]:
    """List available Stable Audio 3 models, cache status, recommended use, and loaded model."""
    try:
        models = []
        for name, spec in MODELS.items():
            cache = check_model_cache(name)
            models.append(
                {
                    "name": spec.name,
                    "repo_id": spec.repo_id,
                    "default_duration": spec.default_duration,
                    "max_duration": spec.max_duration,
                    "description": spec.description,
                    "recommended_use": _MODEL_GUIDANCE.get(name, ""),
                    "cache": cache.to_dict(),
                }
            )
        loaded_model = None
        if "core.engine" in sys.modules:
            from core.engine import get_loaded_model_name

            loaded_model = get_loaded_model_name()
        return {
            "loaded_model": loaded_model,
            "models": models,
        }
    except Exception as exc:
        raise ToolError(f"Failed to list models: {exc}") from exc


@mcp.tool()
def list_recent_outputs_tool(
    limit: Annotated[
        int,
        Field(
            ge=1,
            le=100,
            description="Maximum number of recent WAV files to return (1-100).",
        ),
    ] = 20,
) -> list[dict[str, Any]]:
    """List recent generated WAV files from the project outputs/ folder with embedded metadata."""
    try:
        return list_recent_outputs(limit=max(1, min(100, int(limit))))
    except Exception as exc:
        raise ToolError(f"Failed to list recent outputs: {exc}") from exc


@mcp.tool()
def unload_model_tool() -> dict[str, Any]:
    """Evict the currently cached model from memory and reclaim CUDA VRAM."""
    try:
        evicted = None
        if "core.engine" in sys.modules:
            from core.engine import unload_model

            evicted = unload_model()
        return {
            "ok": True,
            "unloaded_model": evicted,
            "status": f"Unloaded '{evicted}'"
            if evicted
            else "No model was loaded; cache cleared.",
        }
    except StableAudioError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:
        raise ToolError(f"Failed to unload model: {exc}") from exc


if __name__ == "__main__":
    mcp.run(transport="stdio")
