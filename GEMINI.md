# Stable Audio Lab - Development Guidelines & UI Invariants

These guidelines apply to automated and human contributors working on this repository.

## 1. Strict Invariant: Zero Arbitrary Values

- **Do not use arbitrary, speculative, or hardcoded approximations**:
  - Do not invent estimated wait times (e.g., `~9s`, `~10-15s`).
  - Do not invent approximate VRAM numbers (e.g., `~2.5 GB`, `~6.5 GB`).
  - Do not invent artificial progress percentage splits (e.g., `0.15 + 0.75 * step / total`).
  - Do not invent model names or speculative parameter tags. Always use verified official model names (`small-music`, `small-sfx`, `medium`).
- **All reported values must be factual or measured live**:
  - Specifications (max duration, sample rate, channels) must come from verified model configs.
  - Telemetry (VRAM usage, step counts, execution times) must be measured via PyTorch (`torch.cuda.memory_allocated()`) or system timers.
  - Sampling telemetry must measure the diffusion loop, not prompt encoding or VAE decoding. If full isolation is impossible for a sampler (e.g., `steps=1`), report real elapsed time instead of a fabricated minimum.
  - Pass step tuples `progress((current_step, total_steps), desc=..., unit="steps")` for live iteration counts and ETAs. Non-step stages must use indeterminate status `progress(None, desc=...)`.

## 2. Professional UI/UX Standards

- **No "Fake Simplicity"**: Minimal code must not degrade the user experience.
- **Dual Aspect Ratio Verification (16:9 & 8:9)**: When verifying UI changes visually, test 1920x1080 and 960x1080 viewports so controls, sliders, and telemetry remain readable and unclipped.
- **Tab Height Invariance & Zero Clipping**: Sliders, min/max numbers, and labels must not be clipped or wrap unexpectedly. Keep action controls consistent in height across tabs.
- **Inline Typography & Badge Alignment**: Do not apply `display: flex` directly to text paragraphs containing inline badges; keep inline `code` compact and baseline-aligned.
- **Form Checkbox Alignment**: Anchor checkboxes in form groups flush to the left edge.
- **Action Button Standards**: Primary/secondary action buttons (`Generate`, `Clear`) maintain `1rem` text and at least `48px` height.
- **Gradio `track_tqdm=False` Mandatory**: Always set `track_tqdm=False` on `gr.Progress()` so Gradio does not monkeypatch `tqdm` and create duplicate progress bars.
- **In-Place Terminal Progress (`tqdm`)**: Use a single dedicated `tqdm` bar updating in place; never `print()` inside a sampling callback.
- **Silence Third-Party Progress Noise**: Configure `transformers` progress bars in `configure_transformers()` right before model loading, not at package import time.
- **Prompt Examples**: Present prompt templates in scrollable, non-paginated tables (`examples_per_page=100`).
- **Immediate User Feedback**: Acknowledge user actions immediately via `progress(None, desc=...)`.
- **Model Banner**: Each model tab shows the model name, repository ID, max duration, audio format, and cache status from startup. Do not claim a live cache refresh or a download button unless implemented.
- **Error Recovery**: Catch domain exceptions and OOM errors cleanly, clear CUDA memory when needed, and show actionable messages. Do not mask MCP error text; raise `ToolError` with the underlying message.

## 3. Engineering Principles (KISS, DRY, YAGNI)

- **Stay targeted**: Implement focused fixes, verify with tests and relevant smoke checks, and avoid unrelated refactors.
- **Rely on Native Framework Primitives**: Prefer Gradio's queue, `gr.Progress()`, and `gr.Error()` over custom polling or wrapper layers. Keep per-job cancellation events isolated per job id rather than using one global event.
- **Clean Architecture**:
  - Encapsulate parameters in `GenerationConfig` with explicit validation (`math.isfinite`, model max duration, inpaint bounds).
  - Maintain a clean domain exception hierarchy rooted at `StableAudioError`.
  - Keep `core/` lazy: importing `core` or `mcp_server` must not import `torch`, `transformers`, or `stable_audio_3`. Heavy imports belong in `load_model()`/`generate_audio()`.
  - Keep lightweight output/history helpers in `core/outputs.py`; default outputs resolve to the project root `outputs/` directory regardless of the caller's cwd, and returned paths are absolute.
  - Use `pathlib.Path` consistently across all modules.
  - Reconfigure Windows stdout/stderr to UTF-8 in `setup_environment()`.
- **MCP guidance**: Keep model selection explicit for SFX (`medium` with `TrackType: SFX, ` is the recommended default; `generate_sfx_tool` encodes this). Never rely on MCP client `cwd` support; use absolute script/interpreter paths in documented configs.
