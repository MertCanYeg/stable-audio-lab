"""Lightweight output history, metadata, filename, and file-management helpers."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from core.exceptions import GenerationError

# Outputs always default to the project root, regardless of the caller's cwd.
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def slugify(text: str, max_len: int = 30) -> str:
    """Sanitize prompt text into a clean filename slug."""
    text = re.sub(r"[^\w\s-]", "", text or "").strip().lower()
    slug = re.sub(r"[-\s]+", "_", text).strip("_")
    slug = slug[:max_len].rstrip("_")
    return slug if slug else "audio"


def build_output_path(
    output_dir: Union[str, Path],
    model_name: str,
    prompt: str,
    cfg_scale: float,
    seed: int,
) -> Path:
    """Build a unique timestamped output path including model, prompt, CFG, and seed."""
    out_dir = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg_str = f"{float(cfg_scale):g}"
    base = f"{timestamp}_{model_name}_{slugify(prompt)}_cfg{cfg_str}_seed{int(seed)}"
    candidate = out_dir / f"{base}.wav"
    suffix = 2
    while candidate.exists():
        candidate = out_dir / f"{base}_{suffix}.wav"
        suffix += 1
    return candidate


def _format_bytes(n: int) -> str:
    """Format byte count as human-readable string."""
    if n >= 1024**3:
        return f"{n / 1024**3:.1f} GB"
    if n >= 1024**2:
        return f"{n / 1024**2:.0f} MB"
    return f"{n / 1024:.0f} KB"


def read_wav_metadata(wav_path: Union[str, Path]) -> Optional[dict]:
    """Read embedded JSON generation metadata from a WAV file's RIFF comment chunk."""
    path = Path(wav_path)
    if not path.is_file():
        return None
    try:
        import soundfile as sf

        with sf.SoundFile(str(path)) as f:
            raw_comment = f.comment
        if not raw_comment:
            return None
        data = json.loads(raw_comment)
        if isinstance(data, dict) and ("prompt" in data or "model" in data):
            return data
    except Exception:
        return None
    return None


def list_recent_outputs(
    output_dir: Optional[Union[str, Path]] = None,
    limit: int = 100,
) -> list[dict]:
    """List recent WAV files in output_dir (defaults to project outputs/) newest-first."""
    root = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    if not root.is_dir():
        return []

    wav_entries: list[tuple[float, Path]] = []
    for p in root.glob("*.wav"):
        try:
            if p.is_file():
                wav_entries.append((p.stat().st_mtime, p))
        except OSError:
            continue

    wav_entries.sort(key=lambda item: item[0], reverse=True)

    records: list[dict] = []
    for mtime, p in wav_entries[:limit]:
        try:
            size_bytes = p.stat().st_size
        except OSError:
            continue
        meta = read_wav_metadata(p)
        records.append(
            {
                "path": str(p.resolve()),
                "filename": p.name,
                "created": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "size_str": _format_bytes(size_bytes),
                "has_metadata": meta is not None,
                "model": str(meta.get("model", "")) if meta else "",
                "prompt": str(meta.get("prompt", "")) if meta else "",
                "negative_prompt": str(meta.get("negative_prompt", "")) if meta else "",
                "duration": meta.get("duration") if meta else None,
                "steps": meta.get("steps") if meta else None,
                "cfg_scale": meta.get("cfg_scale") if meta else None,
                "seed": meta.get("seed") if meta else None,
            }
        )
    return records


def delete_output_file(
    wav_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
) -> bool:
    """Safely delete a generated WAV file inside output_dir, preventing path traversal."""
    base = (
        Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    ).resolve()
    target = Path(wav_path).resolve()
    try:
        target.relative_to(base)
    except ValueError as e:
        shown_dir = output_dir if output_dir is not None else DEFAULT_OUTPUT_DIR
        raise GenerationError(
            f"Refusing to delete file outside '{shown_dir}': {wav_path}"
        ) from e
    if target.suffix.lower() != ".wav":
        raise GenerationError(f"Refusing to delete non-WAV file: {target.name}")
    if not target.is_file():
        return False
    target.unlink()
    return True
