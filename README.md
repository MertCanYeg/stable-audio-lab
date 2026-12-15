# Stable Audio Lab

[![Tests](https://github.com/MertCanYeg/stable-audio-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/MertCanYeg/stable-audio-lab/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Pixi](https://img.shields.io/badge/Managed%20with-Pixi-orange.svg)](https://pixi.sh)

A local, reproducible workspace for **Stable Audio 3** (`small-music`, `small-sfx`, and `medium`) powered by **Pixi**, with a CLI, a Gradio Web Studio, and a local **MCP server** for agent workflows.

![Stable Audio Lab Web Studio](docs/screenshot.jpeg)

---

## ⚡ Highlights

- **Model Family**: Stability AI's **Stable Audio 3**
  - `small-music`: Fast stereo music generation (up to 120s)
  - `small-sfx`: Lightweight sound-effects/foley generation (up to 120s)
  - `medium`: Unified flagship model for both music and sound design (up to 380s)
- **SFX quality tip**: For the best sound effects, use **`medium`** with prompts prefixed by `TrackType: SFX,`. `small-sfx` is a faster, lighter alternative for drafts and quick iterations; `medium` consistently gives higher-quality results for sound design.
- **Single model for music + SFX**: `medium` handles both music and SFX, so you can keep one model loaded instead of switching between model variants.
- **Declarative Windows environment**: Fully managed by [Pixi](https://pixi.sh) with a committed `pixi.lock` (Windows x64, Python 3.12, PyTorch CUDA 13.2).
- **Hardware accelerated**: Uses NVIDIA GPUs in FP16 when available; CPU fallback works but is much slower (upstream notes `medium` is not designed for CPU use).
- **Interfaces**:
  - **CLI**: Scriptable generation (`pixi run generate`)
  - **Web UI**: Gradio studio with presets, waveforms, CFG sweep, seed batch, remix, inpainting, post-processing, and history (`pixi run ui`)
  - **MCP server**: Local `stdio` tools for agents (`pixi run mcp` or direct Python entrypoint)
  - **Diagnostics**: Environment, GPU, Hugging Face auth, and model cache check (`pixi run check-env`)
  - **Download Manager**: Cache status and pre-download tool (`pixi run download-models`)

---

## 💻 Platform & Hardware Requirements

- **OS**: Windows x64 (the committed `pixi.lock` currently targets `win-64` only). Linux/macOS are not yet covered by the lockfile.
- **GPU**: NVIDIA GPU with a CUDA 13.2-compatible driver recommended. This project has been verified on a **6 GB VRAM** laptop GPU (RTX 4050 Laptop) using FP16 and chunked VAE decoding; `medium` is the heaviest model, especially at long durations.
- **Disk space**: Model weights are large: `small-music` and `small-sfx` are ~3.25 GB each; `medium` is ~9.72 GB. All three together need **~16.2 GB** plus space for generated WAVs in `outputs/`.
- **Cache location**: Models are stored in the standard Hugging Face cache (`~/.cache/huggingface/hub` or `HF_HOME`). Use `pixi run download-models --status` or `pixi run check-env` to inspect it.
- **Internet**: Required for the first download of model weights and tokenizer assets; generation works offline afterwards once all models are downloaded.

---

## 📋 Prerequisites

1. **Pixi** (Windows PowerShell):
   ```powershell
   iwr -useb https://pixi.sh/install.ps1 | iex
   ```
   Restart your terminal after installation so `pixi` is on `PATH`.
2. **Hugging Face Model Access**:
   Stable Audio 3 weights are gated on Hugging Face:
   1. Log in to [Hugging Face](https://huggingface.co).
   2. Accept the model license terms on all model pages you plan to use:
      - [stabilityai/stable-audio-3-small-music](https://huggingface.co/stabilityai/stable-audio-3-small-music)
      - [stabilityai/stable-audio-3-small-sfx](https://huggingface.co/stabilityai/stable-audio-3-small-sfx)
      - [stabilityai/stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium)
   3. Create an Access Token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
   4. Copy `.env.example` to `.env` and paste your token:
      ```powershell
      Copy-Item .env.example .env
      ```
      ```bash
      cp .env.example .env
      ```

---

## 🚀 Quickstart

### 1. Verify Environment & GPU
```powershell
pixi run check-env
```

### 2. Run Automated Test Suite
```powershell
pixi run test
```

### 3. Generate Audio via CLI

> **Recommended for SFX:** use `--model medium` with a prompt starting with `TrackType: SFX,`. Use `small-sfx` only when you want a faster/lighter draft.

```powershell
# Sound effect generation (medium — recommended for best SFX quality)
pixi run generate --model medium --prompt "TrackType: SFX, massive robotic mech powering up with mechanical servo whines and hydraulic hiss" --duration 8

# Short cinematic SFX with negative prompt
pixi run generate --model medium --prompt "TrackType: SFX, colossal cinematic explosion with deep sub-bass shockwave and reverberant tail" --duration 6 --negative-prompt "music, melody, singing, speech, clipping, distortion"

# Lightweight/faster SFX draft (small-sfx)
pixi run generate --model small-sfx --prompt "TrackType: SFX, deep campfire crackling and popping in a dense pine forest with gentle whistling night wind" --duration 15

# Music generation with the flagship unified model
pixi run generate --model medium --prompt "An epic cinematic orchestral trailer theme with thundering percussion, brass swells, and soaring strings" --duration 15

# Fast music draft (small-music)
pixi run generate --prompt "Upbeat funky bassline with warm rhodes piano and crisp drums" --duration 15
```

**Sound effect prompting:** prefix the prompt with `TrackType: SFX,` and then describe the sound, its environment, motion, and timing. This format works with both `medium` and `small-sfx`; `medium` is the unified model for high-fidelity music and sound design and is the recommended choice for game SFX. Use `--negative-prompt` to suppress music, vocals, speech, or other unwanted elements.

All generated `.wav` files are saved to `outputs/` by default as 16-bit PCM CD-quality (44.1 kHz stereo) WAVs, with the model, prompt, negative prompt, actual duration, CFG, steps, and seed embedded in the WAV metadata. Filenames include the timestamp, model, prompt slug, CFG, and seed (with a numeric suffix if a collision would occur). The resolved seed is printed in the terminal and returned in metadata so you can reproduce a track on the same hardware/precision.

**Remix / Inpainting via CLI:**
```powershell
# Remix an existing audio file
pixi run generate --model medium --prompt "Same scene, wider stereo and deeper sub-bass" --init-audio path\to\source.wav --init-noise-level 0.5 --duration 10

# Inpaint a time range (start/end in seconds; end must not exceed duration)
pixi run generate --model medium --prompt "Sword clash with metallic ring" --inpaint-audio path\to\source.wav --inpaint-start 2 --inpaint-end 4 --duration 10
```

### 4. Launch Interactive Web Studio
```powershell
pixi run ui
```
Open `http://127.0.0.1:7860` in your browser.

The UI supports Single generation, CFG Sweep (2–5 CFG values, shared seed), Seed Batch (2–5 variations with incrementing seeds), Audio-to-Audio remix, inpainting, peak normalization, fade-out, and a History tab showing the 100 most recent WAV files. Model cache status is displayed on each tab from startup; use `pixi run download-models` to pre-download models (the UI does not include a separate download button).

Optional launch flags: `pixi run ui -- --port 7861 --host 127.0.0.1 --share`. `--share` or a non-loopback `--host` exposes the app without authentication; only use them on trusted networks.

---

## 🛠️ CLI Options (`generate.py`)

| Flag | Short | Default | Description |
| :--- | :---: | :---: | :--- |
| `--prompt` | `-p` | *required* | Text description of the audio (for SFX use `TrackType: SFX, ...`) |
| `--negative-prompt` | `-n` | `None` | Qualities or sounds to avoid |
| `--model` | `-m` | `small-music` | Model variant: `small-music`, `small-sfx`, or `medium` (prefer `medium` for SFX quality) |
| `--duration` | `-d` | `15.0` | Output duration in seconds (small: up to 120s, medium: up to 380s) |
| `--steps` | `-s` | `8` | Diffusion sampling steps (8 is optimal for post-trained models) |
| `--cfg-scale` | | `1.0` | Classifier-free guidance scale |
| `--seed` | | `-1` | Seed for reproducibility (`-1` for random; seed is logged and returned) |
| `--output` | `-o` | `None` | Custom path to save the output `.wav` file (defaults to project `outputs/`) |
| `--init-audio` | | `None` | Source audio path for Audio-to-Audio remix |
| `--init-noise-level` | | `0.5` | Remix noise strength in `(0.0, 1.0]` |
| `--inpaint-audio` | | `None` | Source audio path for inpainting |
| `--inpaint-start` | | `None` | Inpaint region start in seconds |
| `--inpaint-end` | | `None` | Inpaint region end in seconds |
| `--normalize` | | `False` | Peak-normalize output WAV to -1.0 dBFS |
| `--fade-out` | | `0.0` | Apply a raised-cosine fade-out over the last N seconds |
| `--no-metadata` | | `False` | Disable embedding generation metadata in the output WAV |
| `--verbose` | `-v` | `False` | Print full traceback on errors |

Run `pixi run generate -- --help` for the full list.

---

## 🤖 MCP Server for Agents

The project provides a local **MCP server over `stdio`** so agents can generate game SFX and music without parsing terminal output.

### Tools exposed

- **`generate_sfx_tool`** — **Recommended for game SFX.** Uses the flagship `medium` model, automatically adds `TrackType: SFX, ` when missing, and defaults the negative prompt to `music, melody, singing, speech, vocals` (pass an empty string to disable). Default duration is 5s.
- **`generate_audio_tool`** — Full control: `prompt`, `model` (`small-music` | `small-sfx` | `medium`), `negative_prompt`, `duration`, `steps`, `cfg_scale`, `seed`, `output`, `embed_metadata`, remix (`init_audio`, `init_noise_level`), inpainting (`inpaint_audio`, `inpaint_start`, `inpaint_end`), `normalize_audio`, and `fade_out_seconds`. The default model is `small-music`, so **always pass `model` explicitly for SFX**; `medium` is recommended for both music and SFX quality.
- **`list_models_tool`** — Lists models, cache status, max durations, recommended use, and the currently loaded model.
- **`list_recent_outputs_tool`** — Lists recent WAV files from the project `outputs/` folder with embedded metadata and absolute paths.
- **`unload_model_tool`** — Evicts the cached model and reclaims CUDA VRAM.

Every generation result includes `ok`, an **absolute** `output_path`, `status_message`, `model`, actual `duration`, `requested_duration`, `elapsed`, `speed`, `seed`, `sample_rate`, `channels`, `subtype`, and `file_size_bytes`. Default outputs go to the project's `outputs/` directory regardless of the server's working directory; relative `output` / audio input paths are resolved from the project root. Errors are returned as tool errors with the underlying message (for example, gated-model access failures or invalid duration limits).

### Setup

1. Install the Pixi environment once from the project root:
   ```powershell
   pixi install
   ```
2. Configure your MCP host to launch the server with **absolute paths** (no `cwd` setting required). Replace `C:\Projects\stable-audio-lab` with your clone path:

```json
{
  "mcpServers": {
    "stable-audio-lab": {
      "command": "C:\\Projects\\stable-audio-lab\\.pixi\\envs\\default\\python.exe",
      "args": ["C:\\Projects\\stable-audio-lab\\mcp_server.py"]
    }
  }
}
```

`HF_TOKEN` from the project `.env` is loaded automatically regardless of the process working directory. You can also pass it via your host's `env` configuration if you prefer.

If your MCP client supports a working-directory option, `pixi run mcp` with the project root as cwd also works. The absolute-path configuration above is more portable across clients.

### Timeouts and model switching

- The MCP server starts quickly, but the **first generation call loads torch/transformers and the requested model** (this can take tens of seconds depending on hardware and whether weights need downloading). Subsequent calls with the same model reuse it in memory.
- Some MCP hosts impose tool-call timeouts; if needed, raise the host's MCP tool timeout (for example `MCP_TOOL_TIMEOUT` in Claude Code) for longer generations. Short SFX with `generate_sfx_tool` are the fastest path.
- The server caches one model at a time. Alternating between `small-music` and `medium` evicts and reloads weights; using `medium` for both music and SFX avoids reloads, and `unload_model_tool` lets you free VRAM manually.
- Each MCP host process has its own model cache; on limited VRAM (e.g. 6 GB), prefer a single active MCP host/generation at a time.

---

## 📦 Pre-Downloading Models (Optional)

Inspect cache status or pre-download model weights (all required weight and tokenizer files):

```powershell
# Check cache status of all models
pixi run download-models --status

# Pre-download all models (large: ~16 GB total)
pixi run download-models

# Pre-download specific model(s)
pixi run download-models --models medium
# --model is accepted as an alias:
pixi run download-models --model small-sfx

# Force re-download
pixi run download-models --models medium --force
```

Downloads show Hugging Face progress bars in the terminal. Once complete, models can be used offline.

---

## 📁 Project Structure

```
stable-audio-lab/
├── core/                  # Modular engine & utilities (lazy public exports)
│   ├── compat.py          # Lightweight environment setup, device info, lazy model-load patches
│   ├── registry.py        # Model specs, durations, curated prompt examples
│   ├── storage.py         # Hugging Face cache checks and complete multi-file downloads
│   ├── outputs.py         # Output naming, WAV metadata/history, safe deletion (lightweight)
│   ├── engine.py          # Validation, inference, model cache, post-processing, WAV export
│   └── exceptions.py      # Domain exception hierarchy
├── tests/                 # Unit tests (config validation, UI plans, MCP tools, storage, outputs)
├── app.py                 # Gradio Web Studio (Single / CFG Sweep / Seed Batch / Remix / Inpaint / History)
├── generate.py            # CLI generation tool with tqdm progress & seed capture
├── mcp_server.py          # Local stdio MCP server (SFX + full audio tools, actionable errors)
├── download_models.py     # Model cache inspector & pre-download CLI
├── check_env.py           # Hardware, auth & cache diagnostic script
├── pixi.toml              # Declarative environment & tasks
├── pixi.lock              # Windows x64 dependency lockfile
├── docs/screenshot.jpeg   # Web Studio screenshot
├── .github/workflows/     # Automated test workflow
├── CONTRIBUTING.md        # Development and contribution guide
├── LICENSE                # MIT License
└── .env.example           # Template for Hugging Face access token
```

Generated audio is written to `outputs/` (ignored by git).

---

## 🩺 Troubleshooting

- **401/403 while downloading a model**: Accept the license on the corresponding Hugging Face model page, check that `HF_TOKEN` in `.env` is valid, and verify the token account has access.
- **CUDA not available**: Update your NVIDIA driver for CUDA 13.2 compatibility and run `pixi run check-env`. The environment installs CUDA 13.2 PyTorch wheels on Windows x64.
- **Out of memory (GPU or RAM)**: Reduce duration, unload the model (`Unload VRAM` in the UI or `unload_model_tool`), close other GPU/RAM-heavy apps, or try `small-sfx`/`small-music` for drafts. On 6 GB VRAM, keep other GPU apps closed while using `medium`.
- **First generation is slow**: The first call loads the model weights (and may download them). Pre-download with `pixi run download-models` and reuse the same model for subsequent calls.
- **Model shows "Not Downloaded" in UI**: The banner reflects cache status at UI startup. Run `pixi run download-models --status` to check current status, or generate once and refresh the page.
- **Fast CLI help**: `pixi run generate -- --help` does not import torch, so it returns quickly.

---

## 💻 Running on Another Computer

```powershell
git clone https://github.com/MertCanYeg/stable-audio-lab.git
cd stable-audio-lab
Copy-Item .env.example .env   # add your HF_TOKEN
pixi run ui                   # installs the environment and launches the studio
```

To pull the latest updates (requires a clean git working tree):
```powershell
pixi run update
```

---

## 📄 License

This project's source code is licensed under the [MIT License](LICENSE).

Model weights are provided by Stability AI under the **Stability AI Community License** (`stable-audio-community`); the model card links to the license terms, and commercial use is governed by [https://stability.ai/license](https://stability.ai/license). The models also include components under the **Gemma Terms of Use** (including use restrictions). Review those terms before distributing generated assets, especially for commercial games.
