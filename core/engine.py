"""Inference engine, memory lifecycle, and audio export for Stable Audio Lab."""

from __future__ import annotations

import gc
import json
import math
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Tuple, Union

import numpy as np
from safetensors.torch import load_file
import soundfile as sf
import torch
from tqdm import tqdm

from core.compat import configure_transformers, enable_flex_attention_fallback
from core.exceptions import GenerationCancelledError, GenerationError
from core.outputs import (
    DEFAULT_OUTPUT_DIR,
    _format_bytes,
    build_output_path,
    delete_output_file,
    list_recent_outputs,
    read_wav_metadata,
    slugify,
)
from core.registry import get_model_spec
from core.storage import MODEL_FILES, ensure_model_ready

_MODEL_CACHE: dict = {}
_INFERENCE_LOCK = threading.Lock()


def validate_cfg_sweep(
    text: str,
    min_count: int = 2,
    max_count: int = 5,
    min_val: float = 1.0,
    max_val: float = 15.0,
) -> tuple[bool, list[float], str]:
    """Validate comma-separated CFG sweep input string.

    Returns:
        tuple[bool, list[float], str]: (is_valid, parsed_values, error_or_info_message)
    """
    if not text or not text.strip():
        return (
            False,
            [],
            "Please enter 2 to 5 numbers between 1.0 and 15.0 separated by commas.",
        )

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return (
            False,
            [],
            "Please enter 2 to 5 numbers between 1.0 and 15.0 separated by commas.",
        )

    parsed: list[float] = []
    invalid_tokens: list[str] = []
    out_of_bounds: list[str] = []

    for part in parts:
        try:
            val = float(part)
            if val < min_val or val > max_val:
                out_of_bounds.append(part)
            else:
                parsed.append(round(val, 2))
        except ValueError:
            invalid_tokens.append(part)

    if invalid_tokens:
        tokens_str = ", ".join(f"'{t}'" for t in invalid_tokens)
        return (
            False,
            [],
            f"Invalid numeric value(s): {tokens_str}. Must be numbers between {min_val:.1f} and {max_val:.1f}.",
        )

    if out_of_bounds:
        vals_str = ", ".join(out_of_bounds)
        return (
            False,
            [],
            f"Value(s) {vals_str} out of range. Each CFG must be between {min_val:.1f} and {max_val:.1f}.",
        )

    if len(parsed) < min_count:
        return (
            False,
            parsed,
            f"Too few values ({len(parsed)} entered). Sweep requires at least {min_count} variations.",
        )

    if len(parsed) > max_count:
        return (
            False,
            parsed,
            f"Too many values ({len(parsed)} entered). Sweep supports at most {max_count} variations.",
        )

    return (
        True,
        parsed,
        f"Valid: {len(parsed)} variations ({', '.join(str(v) for v in parsed)})",
    )


def parse_cfg_sweep(text: str, default: Optional[list[float]] = None) -> list[float]:
    """Parse comma-separated CFG values, ignoring invalid tokens. Returns up to 5 values."""
    fallback = list(default) if default is not None else [1.0, 1.5, 2.0, 3.0]
    if not text or not text.strip():
        return fallback
    parsed = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = float(part)
            if val >= 0:
                parsed.append(round(val, 2))
        except ValueError:
            continue
    return parsed[:5] if parsed else fallback


def _gpu_mem_summary() -> str:
    """Return current GPU memory usage as a formatted string, or empty if no GPU."""
    if not torch.cuda.is_available():
        return ""
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    total = torch.cuda.get_device_properties(0).total_memory
    return (
        f"VRAM: {_format_bytes(allocated)} allocated, "
        f"{_format_bytes(reserved)} reserved / {_format_bytes(total)} total"
    )


@dataclass
class GenerationConfig:
    """Parameters for audio generation with validation."""

    prompt: str
    model_name: str = "small-music"
    negative_prompt: Optional[str] = None
    duration: float = 15.0
    steps: int = 8
    cfg_scale: float = 1.0
    seed: int = -1
    output_path: Optional[Union[str, Path]] = None
    embed_metadata: bool = True
    chunked_decode: Optional[bool] = True
    init_audio_path: Optional[Union[str, Path]] = None
    init_noise_level: float = 0.5
    inpaint_audio_path: Optional[Union[str, Path]] = None
    inpaint_start: Optional[float] = None
    inpaint_end: Optional[float] = None
    normalize_audio: bool = False
    fade_out_seconds: float = 0.0

    def validate(self) -> None:
        """Validate generation parameters, raising StableAudioError on failure."""
        spec = get_model_spec(self.model_name)
        if not self.prompt or not self.prompt.strip():
            raise GenerationError("Please enter a text prompt.")
        if not math.isfinite(float(self.duration)):
            raise GenerationError(
                f"Duration must be a finite number (got {self.duration})."
            )
        if float(self.duration) <= 0.0:
            raise GenerationError(
                f"Duration must be greater than 0 seconds (got {self.duration})."
            )
        if float(self.duration) > spec.max_duration:
            raise GenerationError(
                f"Duration {float(self.duration):g}s exceeds maximum of {spec.max_duration:g}s "
                f"for model '{self.model_name}'."
            )
        if not math.isfinite(float(self.steps)) or int(self.steps) < 1:
            raise GenerationError(f"Steps must be at least 1 (got {self.steps}).")
        if not math.isfinite(float(self.cfg_scale)) or float(self.cfg_scale) < 0.0:
            raise GenerationError(
                f"CFG scale must be a finite non-negative value (got {self.cfg_scale})."
            )
        if not math.isfinite(float(self.init_noise_level)) or not (
            0.0 < float(self.init_noise_level) <= 1.0
        ):
            raise GenerationError(
                f"init_noise_level must be in (0.0, 1.0] (got {self.init_noise_level})."
            )
        if self.init_audio_path is not None and self.inpaint_audio_path is not None:
            raise GenerationError(
                "Cannot use both init_audio_path and inpaint_audio_path in the same generation."
            )
        if self.init_audio_path is not None:
            if not Path(self.init_audio_path).is_file():
                raise GenerationError(
                    f"Source audio file not found: {self.init_audio_path}"
                )
        if self.inpaint_audio_path is not None:
            if not Path(self.inpaint_audio_path).is_file():
                raise GenerationError(
                    f"Inpaint source audio file not found: {self.inpaint_audio_path}"
                )
            if self.inpaint_start is None or self.inpaint_end is None:
                raise GenerationError(
                    "Inpainting requires both inpaint_start and inpaint_end seconds."
                )
            if not (
                math.isfinite(float(self.inpaint_start))
                and math.isfinite(float(self.inpaint_end))
            ):
                raise GenerationError(
                    f"Inpaint range must use finite seconds: start={self.inpaint_start}s, end={self.inpaint_end}s."
                )
            if float(self.inpaint_start) < 0.0 or float(self.inpaint_end) <= float(
                self.inpaint_start
            ):
                raise GenerationError(
                    f"Invalid inpaint range: start={self.inpaint_start}s, end={self.inpaint_end}s."
                )
            if float(self.inpaint_start) >= float(self.duration):
                raise GenerationError(
                    f"Inpaint start ({self.inpaint_start}s) must be earlier than duration ({self.duration}s)."
                )
            if float(self.inpaint_end) > float(self.duration):
                raise GenerationError(
                    f"Inpaint end ({self.inpaint_end}s) must not exceed duration ({self.duration}s)."
                )
        if (
            not math.isfinite(float(self.fade_out_seconds))
            or float(self.fade_out_seconds) < 0.0
        ):
            raise GenerationError(
                f"fade_out_seconds must be a finite non-negative value (got {self.fade_out_seconds})."
            )

    def resolve_seed(self) -> int:
        """Resolve random seed if set to -1."""
        return (
            random.randint(0, 2**31 - 1)
            if (self.seed is None or int(self.seed) == -1)
            else int(self.seed)
        )


class GenerationResult(NamedTuple):
    """Result of an audio generation run, unpackable as (output_path_str, status_message)."""

    output_path: str
    status_message: str
    duration: float
    elapsed: float
    speed: float
    seed: int

    def __iter__(self):
        # Enables direct unpacking: `out_file, status = generate_audio(...)`
        return iter((self.output_path, self.status_message))


def _emit_log(msg: str, status_cb: Optional[Callable[[str], None]] = None) -> None:
    """Print to stdout and notify status callback with identical message."""
    print(msg)
    if status_cb:
        status_cb(msg)


def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    """Raise GenerationCancelledError if cancellation was requested."""
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelledError("Generation cancelled.")


def get_loaded_model_name() -> Optional[str]:
    """Return the name of the currently cached model, or None if none is loaded."""
    return next(iter(_MODEL_CACHE), None)


def _clear_model_cache() -> Optional[str]:
    """Evict the cached model from memory and reclaim CUDA/CPU allocations."""
    if not _MODEL_CACHE:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None
    evicted = next(iter(_MODEL_CACHE))
    _MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return evicted


def unload_model() -> Optional[str]:
    """Thread-safely evict the cached model from memory, raising GenerationError if busy."""
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise GenerationError(
            "Cannot unload model while generation is in progress. Stop generation first."
        )
    try:
        return _clear_model_cache()
    finally:
        _INFERENCE_LOCK.release()


def load_model(
    model_name: str,
    use_half: bool = True,
    progress=None,
    status_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
):
    """Load model weights into GPU memory with granular stage-by-stage progress reporting."""
    _check_cancelled(cancel_event)

    if model_name in _MODEL_CACHE:
        cached_msg = f"[load] Using cached '{model_name}' ({'fp16' if use_half and torch.cuda.is_available() else 'fp32'})."
        _emit_log(cached_msg, status_callback)
        return _MODEL_CACHE[model_name]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = (device == "cuda") and use_half
    precision = "fp16" if half else "fp32"

    # Evict previous model if switching
    if _MODEL_CACHE:
        prev_name = next(iter(_MODEL_CACHE))
        evict_msg = (
            f"[load] Evicting '{prev_name}' from memory to load '{model_name}'..."
        )
        _emit_log(evict_msg, status_callback)
        _clear_model_cache()

    def _download_progress(pct: float, desc: str) -> None:
        _emit_log(f"[download] {desc}", status_callback)
        if progress:
            total_files = len(MODEL_FILES)
            progress(
                (int(round(pct * total_files)), total_files), desc=desc, unit="file"
            )

    ensure_model_ready(model_name, progress_callback=_download_progress)
    _check_cancelled(cancel_event)

    configure_transformers()
    enable_flex_attention_fallback()

    from stable_audio_3.factory import create_diffusion_cond_from_config
    from stable_audio_3.loading_utils import copy_state_dict
    from stable_audio_3.model import StableAudioModel, all_models

    model_cfg = all_models[model_name]
    cfg_path, ckpt_path = model_cfg.resolve()
    with open(cfg_path) as f:
        model_config = json.load(f)

    t0 = time.time()
    model = None
    sd = None

    try:
        # Stage 1: Architecture & T5 conditioner
        _check_cancelled(cancel_event)
        stage1_msg = (
            f"[load] [1/4] Building '{model_name}' architecture & text encoder..."
        )
        if progress:
            progress((1, 4), desc=stage1_msg, unit="stage")
        _emit_log(stage1_msg, status_callback)
        model = create_diffusion_cond_from_config(model_config)

        # Stage 2: Reading safetensors weights from disk
        _check_cancelled(cancel_event)
        if progress:
            progress(
                (2, 4),
                desc="[load] [2/4] Reading safetensors weights from disk...",
                unit="stage",
            )
        t_read = time.time()
        sd = load_file(ckpt_path)
        stage2_done = f"[load] [2/4] Read {len(sd)} weights from disk in {time.time() - t_read:.2f}s."
        _emit_log(stage2_done, status_callback)

        # Stage 3: Mapping state dict
        _check_cancelled(cancel_event)
        if progress:
            progress(
                (3, 4), desc="[load] [3/4] Mapping weights into model...", unit="stage"
            )
        t_copy = time.time()
        copy_state_dict(model, sd)
        stage3_done = (
            f"[load] [3/4] Mapped {len(sd)} weights in {time.time() - t_copy:.2f}s."
        )
        _emit_log(stage3_done, status_callback)
        del sd
        sd = None
        gc.collect()

        # Stage 4: Transfer to device (cast directly to fp16 during transfer to avoid fp32 VRAM spike)
        _check_cancelled(cancel_event)
        stage4_start = (
            f"[load] [4/4] Transferring weights to {device.upper()} ({precision})..."
        )
        if progress:
            progress((4, 4), desc=stage4_start, unit="stage")
        t_xfer = time.time()
        model.eval().requires_grad_(False)
        if half:
            model.to(device=device, dtype=torch.float16)
        else:
            model.to(device=device)
        stage4_done = f"[load] [4/4] Transferred to {device.upper()} in {time.time() - t_xfer:.2f}s."
        _emit_log(stage4_done, status_callback)
    except Exception:
        if sd is not None:
            del sd
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    wrapped = StableAudioModel(model, model_config, device, half)
    wrapped.use_lora = False
    wrapped.lora_names = []

    elapsed = time.time() - t0
    mem_summary = _gpu_mem_summary() if torch.cuda.is_available() else ""
    mem_str = f" ({mem_summary})" if mem_summary else ""
    load_done = f"[load] Loaded '{model_name}' in {elapsed:.2f}s{mem_str}."
    _emit_log(load_done, status_callback)

    _MODEL_CACHE[model_name] = wrapped
    return wrapped


def preload_model(
    model_name: str,
    progress=None,
    status_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
):
    """Load or reuse a model while holding the shared inference lock.

    UI preloading uses this instead of calling load_model directly so it cannot
    evict or allocate a model while another tab is still generating on the GPU.
    """
    _check_cancelled(cancel_event)
    while not _INFERENCE_LOCK.acquire(timeout=0.1):
        _check_cancelled(cancel_event)
    try:
        return load_model(
            model_name,
            progress=progress,
            status_callback=status_callback,
            cancel_event=cancel_event,
        )
    finally:
        _INFERENCE_LOCK.release()


def _format_tqdm_stats(fmt: dict, current: int, total_steps: int) -> str:
    """Format elapsed time, remaining ETA, and rate from tqdm's format_dict to match terminal output."""
    elapsed = float(fmt.get("elapsed") or 0.0)
    rate = fmt.get("rate")
    if rate is None and elapsed > 0 and current > 1:
        rate = (current - 1) / elapsed
    if not rate or rate <= 0:
        return ""
    remaining = max(0.0, (total_steps - current) / rate)
    rate_str = f"{rate:.2f}step/s" if rate >= 1.0 else f"{1.0 / rate:.2f}s/step"
    return f"[{tqdm.format_interval(elapsed)}<{tqdm.format_interval(remaining)}, {rate_str}]"


def generate_audio(
    model_name: Optional[str] = None,
    prompt: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    duration: float = 15.0,
    steps: int = 8,
    cfg_scale: float = 1.0,
    seed: int = -1,
    output_path: Optional[Union[str, Path]] = None,
    embed_metadata: bool = True,
    progress=None,
    step_callback: Optional[Callable[[int, int], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
    config: Optional[GenerationConfig] = None,
    cancel_event: Optional[threading.Event] = None,
) -> GenerationResult:
    """Generate audio from text prompt with reproducible seed and 16-bit PCM WAV export.

    Accepts either a GenerationConfig instance or individual keyword arguments.
    Returns a GenerationResult that can be directly unpacked as (out_path_str, status_str).
    """
    if config is not None:
        cfg = config
    else:
        cfg = GenerationConfig(
            model_name=model_name or "small-music",
            prompt=prompt or "",
            negative_prompt=negative_prompt,
            duration=duration,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            output_path=output_path,
            embed_metadata=embed_metadata,
        )

    cfg.validate()
    _check_cancelled(cancel_event)
    prompt_clean = cfg.prompt.strip()
    resolved_seed = cfg.resolve_seed()
    neg = (
        cfg.negative_prompt.strip()
        if cfg.negative_prompt and cfg.negative_prompt.strip()
        else None
    )
    total_steps = int(cfg.steps)

    # Terminal: log full generation parameters with single-line whitespace normalization
    prompt_display = " ".join(prompt_clean.split())
    print(f"\n{'=' * 60}")
    _emit_log(
        f"[generate] model={cfg.model_name} duration={cfg.duration:.1f}s steps={total_steps} "
        f"cfg={cfg.cfg_scale} seed={resolved_seed}",
        status_callback,
    )
    _emit_log(f'[generate] prompt="{prompt_display}"', status_callback)
    if neg:
        neg_display = " ".join(neg.split())
        _emit_log(f'[generate] negative="{neg_display}"', status_callback)
    print(f"{'=' * 60}")

    if not _INFERENCE_LOCK.acquire(blocking=False):
        _emit_log(
            "[queue] Waiting for previous generation to finish...", status_callback
        )
        while not _INFERENCE_LOCK.acquire(timeout=0.1):
            _check_cancelled(cancel_event)

    try:
        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Stage 1: Granular Model loading
        model = load_model(
            cfg.model_name,
            progress=progress,
            status_callback=status_callback,
            cancel_event=cancel_event,
        )
        sample_size = model.model_config.get("sample_size", 5292032)
        load_elapsed = time.time() - start_time

        _check_cancelled(cancel_event)

        # Stage 2: Text encoding + diffusion sampling
        if progress:
            progress(
                (0, None), desc="Encoding text prompt with T5 conditioning...", unit=""
            )
        encode_msg = f"[generate] Encoding prompt and starting diffusion sampling ({total_steps} steps)..."
        _emit_log(encode_msg, status_callback)

        pbar = None
        first_step_time: float | None = None
        diffusion_start: float | None = None
        diffusion_elapsed: float = 0.0
        diffusion_end: float | None = None
        generate_call_start: float = time.time()

        def _on_step(info: dict):
            nonlocal \
                pbar, \
                first_step_time, \
                diffusion_start, \
                diffusion_elapsed, \
                diffusion_end
            _check_cancelled(cancel_event)
            now = time.time()
            current = info.get("i", 0) + 1

            # Live terminal progress bar (displayed for both UI and CLI runs)
            if pbar is None:
                pbar = tqdm(
                    total=total_steps,
                    desc=f"Sampling [{cfg.model_name}]",
                    unit="step",
                    ncols=70,
                    leave=True,
                )
            delta = max(0, current - pbar.n)
            if delta:
                pbar.update(delta)
            else:
                pbar.refresh()
            speed_str = _format_tqdm_stats(pbar.format_dict, current, total_steps)
            if current >= total_steps:
                pbar.close()
                pbar = None
                diffusion_end = now

            # External caller callback (if provided)
            if step_callback:
                step_callback(current, total_steps)

            # Track isolated diffusion loop duration for final summary metrics
            if first_step_time is None:
                first_step_time = now
            elif diffusion_start is None:
                diffusion_start = first_step_time - (now - first_step_time)

            if current >= total_steps:
                if diffusion_start is not None:
                    diffusion_elapsed = now - diffusion_start
                else:
                    diffusion_elapsed = max(0.001, now - generate_call_start)

            # Live UI status & sampling progress bar callback (compact 12-char bar)
            if status_callback:
                pct = int((current / total_steps) * 100)
                bar_len = 12
                filled = int(bar_len * current / total_steps)
                bar = "█" * filled + "░" * (bar_len - filled)
                status_suffix = f" {speed_str}" if speed_str else ""
                status_callback(
                    f"[sampling] Step {current}/{total_steps} ({pct}%) [{bar}]{status_suffix}"
                )
            if current >= total_steps:
                _emit_log(
                    "[generate] Sampling complete — decoding audio latents (VAE)...",
                    status_callback,
                )

            # Gradio progress tracking (step tuple + live tqdm telemetry)
            if progress:
                if current >= total_steps:
                    prog_desc = f"Decoding [{cfg.model_name}] (VAE)..."
                else:
                    prog_desc = (
                        f"Sampling [{cfg.model_name}] {speed_str}"
                        if speed_str
                        else f"Sampling [{cfg.model_name}]"
                    )
                progress((current, total_steps), desc=prog_desc, unit="steps")

        audio = None
        try:
            init_audio_input = None
            inpaint_audio_input = None
            if cfg.init_audio_path is not None:
                _emit_log(
                    f"[generate] Loading source audio for remix: {Path(cfg.init_audio_path).name} (noise={cfg.init_noise_level:.2f})",
                    status_callback,
                )
                init_audio_input = _load_source_audio(cfg.init_audio_path)
            elif cfg.inpaint_audio_path is not None:
                _emit_log(
                    f"[generate] Loading source audio for inpainting ({cfg.inpaint_start:.1f}s - {cfg.inpaint_end:.1f}s): "
                    f"{Path(cfg.inpaint_audio_path).name}",
                    status_callback,
                )
                inpaint_audio_input = _load_source_audio(cfg.inpaint_audio_path)

            generate_call_start = time.time()
            audio = model.generate(
                prompt=prompt_clean,
                negative_prompt=neg,
                duration=float(cfg.duration),
                steps=total_steps,
                cfg_scale=float(cfg.cfg_scale),
                seed=resolved_seed,
                sample_size=sample_size,
                init_audio=init_audio_input,
                init_noise_level=float(cfg.init_noise_level),
                inpaint_audio=inpaint_audio_input,
                inpaint_mask_start_seconds=float(cfg.inpaint_start)
                if inpaint_audio_input is not None
                else None,
                inpaint_mask_end_seconds=float(cfg.inpaint_end)
                if inpaint_audio_input is not None
                else None,
                chunked_decode=cfg.chunked_decode,
                callback=_on_step,
                disable_tqdm=True,
            )
        finally:
            if pbar is not None:
                pbar.close()
                pbar = None

        try:
            _check_cancelled(cancel_event)

            if (
                diffusion_elapsed <= 0.0
                and diffusion_start is not None
                and diffusion_end is not None
            ):
                diffusion_elapsed = max(0.001, diffusion_end - diffusion_start)
            elif diffusion_elapsed <= 0.0:
                diffusion_elapsed = max(0.001, time.time() - generate_call_start)

            sample_speed = (
                total_steps / diffusion_elapsed if diffusion_elapsed > 0 else 0.0
            )
            sample_done_msg = (
                f"[generate] Sampling completed in {diffusion_elapsed:.2f}s "
                f"({sample_speed:.1f} steps/s)"
            )
            print()
            _emit_log(sample_done_msg, status_callback)

            # Stage 3: Export decoded audio to WAV
            if progress:
                progress((total_steps, total_steps), desc="Saving WAV...", unit="steps")
            _emit_log("[generate] Saving WAV...", status_callback)
            decode_start = time.time()

            if cfg.output_path:
                out_file = Path(cfg.output_path).expanduser()
                if out_file.suffix.lower() != ".wav":
                    out_file = out_file.with_suffix(".wav")
                out_file.parent.mkdir(parents=True, exist_ok=True)
            else:
                DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                out_file = build_output_path(
                    DEFAULT_OUTPUT_DIR,
                    cfg.model_name,
                    prompt_clean,
                    cfg.cfg_scale,
                    resolved_seed,
                )
            out_file = out_file.resolve()

            sample_rate = model.model.sample_rate
            audio_tensor = audio[0].detach().cpu().clamp(-1.0, 1.0)
            audio_np = audio_tensor.numpy().T
            audio_np = apply_post_processing(
                audio_np,
                sample_rate=sample_rate,
                normalize=cfg.normalize_audio,
                fade_out_seconds=float(cfg.fade_out_seconds),
            )
            channels = audio_np.shape[1] if audio_np.ndim > 1 else 1
            actual_duration = (
                round(float(audio_np.shape[0]) / float(sample_rate), 3)
                if sample_rate
                else 0.0
            )

            with sf.SoundFile(
                str(out_file),
                mode="w",
                samplerate=sample_rate,
                channels=channels,
                subtype="PCM_16",
            ) as f:
                if cfg.embed_metadata:
                    meta = {
                        "model": cfg.model_name,
                        "prompt": prompt_clean,
                        "negative_prompt": neg or "",
                        "duration": actual_duration,
                        "requested_duration": float(cfg.duration),
                        "steps": total_steps,
                        "cfg_scale": float(cfg.cfg_scale),
                        "seed": resolved_seed,
                        "normalize_audio": bool(cfg.normalize_audio),
                        "fade_out_seconds": float(cfg.fade_out_seconds),
                    }
                    f.comment = json.dumps(meta)
                    f.title = prompt_clean[:100]
                    f.artist = "Stable Audio Lab"
                f.write(audio_np)

            # Total decode time: VAE latent decoding inside model.generate + disk write
            if diffusion_end is not None:
                decode_elapsed = time.time() - diffusion_end
            else:
                decode_elapsed = time.time() - decode_start

            file_size = out_file.stat().st_size
        finally:
            if audio is not None:
                del audio
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if progress:
            progress(1.0, desc="Complete")

        total_elapsed = time.time() - start_time
        speed = round(sample_speed, 1)

        # Synchronized telemetry breakdown
        _emit_log(
            f"[generate] Decoded and saved in {decode_elapsed:.2f}s", status_callback
        )
        _emit_log(
            f"[generate] Output: {out_file.name} "
            f"({_format_bytes(file_size)}, {channels}ch, {sample_rate}Hz, PCM_16)",
            status_callback,
        )
        if torch.cuda.is_available():
            _emit_log(f"[generate] {_gpu_mem_summary()}", status_callback)
        _emit_log(
            f"[generate] Total: {total_elapsed:.2f}s "
            f"(load={load_elapsed:.1f}s, sample={diffusion_elapsed:.1f}s, decode={decode_elapsed:.1f}s)",
            status_callback,
        )
        print(f"{'=' * 60}\n")

        # UI status: clean user-facing summary
        status_msg = (
            f"Generated {actual_duration:.1f}s audio in {total_elapsed:.2f}s ({speed} steps/s) | "
            f"Model: {cfg.model_name} | Seed: {resolved_seed} | Saved: {out_file.name}"
        )

        return GenerationResult(
            output_path=str(out_file),
            status_message=status_msg,
            duration=actual_duration,
            elapsed=round(total_elapsed, 2),
            speed=speed,
            seed=resolved_seed,
        )
    finally:
        _INFERENCE_LOCK.release()


def _load_source_audio(audio_path: Union[str, Path]) -> Tuple[int, torch.Tensor]:
    """Load an audio file as a (sample_rate, channels-first float32 tensor) tuple."""
    path = Path(audio_path)
    if not path.is_file():
        raise GenerationError(f"Audio file not found: {audio_path}")
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:
        raise GenerationError(f"Failed to read audio file '{path.name}': {e}") from e
    tensor = torch.from_numpy(data.T.copy())
    return int(sr), tensor


def apply_post_processing(
    audio_np: np.ndarray,
    sample_rate: int,
    normalize: bool = False,
    fade_out_seconds: float = 0.0,
) -> np.ndarray:
    """Apply optional raised-cosine fade-out and -1 dBFS peak normalization."""
    out = np.array(audio_np, dtype=np.float32, copy=True)
    if out.size == 0:
        return out

    if fade_out_seconds > 0.0 and sample_rate > 0:
        fade_samples = min(out.shape[0], int(round(fade_out_seconds * sample_rate)))
        if fade_samples > 1:
            curve = 0.5 * (
                1.0 + np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32))
            )
            if out.ndim > 1:
                out[-fade_samples:] *= curve[:, None]
            else:
                out[-fade_samples:] *= curve
        elif fade_samples == 1:
            out[-1] = 0.0

    if normalize:
        peak = float(np.max(np.abs(out)))
        if peak > 1e-8:
            target_peak = float(10.0 ** (-1.0 / 20.0))
            out *= target_peak / peak

    return np.clip(out, -1.0, 1.0)
