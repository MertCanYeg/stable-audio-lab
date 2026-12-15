# Contributing

Thanks for considering a contribution to Stable Audio Lab.

## Development setup

1. Install [Pixi](https://pixi.sh) and run from the project root:
   ```powershell
   pixi install
   copy .env.example .env   # add HF_TOKEN for gated model downloads
   ```
2. Run the unit tests before opening a pull request:
   ```powershell
   pixi run test
   ```
3. For manual checks:
   ```powershell
   pixi run check-env
   pixi run ui
   ```

The committed `pixi.lock` currently targets **Windows x64** with Python 3.12 and CUDA 13.2 PyTorch wheels. Unit tests run on CPU-only CI via `.github/workflows/tests.yml` and do not download model weights or require a GPU.

## Code guidelines

- Keep `core/` import-light: avoid eager `torch`/`transformers`/`stable_audio_3` imports at package import time. Use lazy imports for CLI/MCP startup paths and the lightweight helpers in `core/outputs.py`.
- Validate user input in `GenerationConfig.validate()` (finite numbers, model duration limits, inpaint bounds).
- Report measured values only (actual WAV duration, timing, VRAM); do not hardcode guessed telemetry or estimated wait times.
- Use `ToolError` with actionable messages for MCP tool failures so agents receive the underlying error text.
- Default outputs belong in the project `outputs/` directory and returned output paths must be absolute.
- Keep tests hermetic and fast (no real model downloads or GPU inference).

## Pull requests and commits

- Follow [Conventional Commits](https://www.conventionalcommits.org/): `feat(scope): ...`, `fix(scope): ...`, `docs: ...`, `test: ...`, `ci: ...`, `refactor: ...`.
- One logical change per commit; explain the motivation in the commit body when useful.
- Do not commit `.env`, generated WAV files, or `outputs/`.
- Include a short summary, affected areas, and test evidence in the PR description.
- For UI changes, verify both wide (16:9) and split-screen (8:9) layouts and check the browser console for errors.

## Prompt/model notes

- For sound effects, prefer the `medium` model with prompts beginning `TrackType: SFX, `.
- `small-sfx` is a lighter/faster draft model; keep it available for low-resource use but do not present it as the highest-quality SFX choice.
- Model weights are subject to the Stability AI Community License and Gemma Terms of Use; see `README.md` for links.
