"""Unit tests for Stable Audio Lab core modules."""

import unittest

from core.compat import get_device_info, setup_environment
from core.engine import (
    _INFERENCE_LOCK,
    _MODEL_CACHE,
    GenerationConfig,
    GenerationResult,
    apply_post_processing,
    delete_output_file,
    generate_audio,
    get_loaded_model_name,
    list_recent_outputs,
    parse_cfg_sweep,
    preload_model,
    read_wav_metadata,
    slugify,
    unload_model,
    validate_cfg_sweep,
)
from core.exceptions import (
    GenerationCancelledError,
    GenerationError,
    ModelNotFoundError,
    StableAudioError,
)
from core.registry import MODELS, ModelSpec, get_model_spec
from core.storage import CacheStatus, check_model_cache, is_model_cached


def _make_set_event():
    import threading

    event = threading.Event()
    event.set()
    return event


class TestSlugify(unittest.TestCase):
    """Test slugify function for prompt sanitization."""

    def test_basic_slug(self):
        self.assertEqual(slugify("Upbeat funky bassline"), "upbeat_funky_bassline")

    def test_special_characters(self):
        self.assertEqual(
            slugify("80s Japanese City-Pop! (w/ bright slap bass)"),
            "80s_japanese_city_pop_w_bright",
        )

    def test_empty_and_whitespace(self):
        self.assertEqual(slugify(""), "audio")
        self.assertEqual(slugify("    "), "audio")
        self.assertEqual(slugify("!!!???"), "audio")

    def test_trailing_punctuation_stripped(self):
        slug = slugify("Fast aggressive heavy metal...")
        self.assertFalse(slug.endswith("_"))
        self.assertFalse(slug.startswith("_"))


class TestRegistry(unittest.TestCase):
    """Test model registry and specifications."""

    def test_models_exist(self):
        self.assertIn("small-music", MODELS)
        self.assertIn("small-sfx", MODELS)
        self.assertIn("medium", MODELS)

    def test_get_model_spec(self):
        spec = get_model_spec("small-music")
        self.assertIsInstance(spec, ModelSpec)
        self.assertEqual(spec.name, "small-music")
        self.assertGreater(spec.max_duration, 0)
        self.assertGreater(spec.default_duration, 0)
        self.assertTrue(len(spec.examples) > 0)

    def test_get_model_spec_invalid(self):
        with self.assertRaises(ModelNotFoundError):
            get_model_spec("nonexistent-model")


class TestCompat(unittest.TestCase):
    """Test platform and hardware compatibility helpers."""

    def test_setup_environment_idempotent(self):
        setup_environment()
        setup_environment()

    def test_device_info(self):
        info = get_device_info()
        self.assertIsInstance(info, str)
        self.assertTrue(len(info) > 0)
        self.assertIn("Hardware", info)


class TestStorage(unittest.TestCase):
    """Test model cache status checking."""

    def test_check_model_cache_structure(self):
        st = check_model_cache("small-music")
        self.assertIsInstance(st, CacheStatus)
        self.assertIsInstance(st.downloaded, bool)
        self.assertIsInstance(st.size_gb, float)
        self.assertIsInstance(st.status_text, str)

        d = st.to_dict()
        self.assertIn("downloaded", d)
        self.assertIn("size_gb", d)
        self.assertIn("status_text", d)

    def test_is_model_cached(self):
        self.assertIsInstance(is_model_cached("small-music"), bool)


class TestGenerationConfig(unittest.TestCase):
    """Test GenerationConfig dataclass and validation."""

    def test_valid_config(self):
        cfg = GenerationConfig(
            prompt="funky bass", duration=15.0, steps=8, cfg_scale=1.0
        )
        cfg.validate()
        self.assertEqual(cfg.prompt, "funky bass")

    def test_empty_prompt_raises(self):
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="").validate()
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="   ").validate()

    def test_negative_duration_raises(self):
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="rock", duration=-5.0).validate()
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="rock", duration=0.0).validate()

    def test_invalid_steps_raises(self):
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="rock", steps=0).validate()
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="rock", steps=-1).validate()

    def test_invalid_cfg_raises(self):
        with self.assertRaises(GenerationError):
            GenerationConfig(prompt="rock", cfg_scale=-0.5).validate()

    def test_invalid_model_raises(self):
        with self.assertRaises(ModelNotFoundError):
            GenerationConfig(model_name="nonexistent-model", prompt="rock").validate()

    def test_chunked_decode_default_true(self):
        cfg = GenerationConfig(prompt="test")
        self.assertTrue(cfg.chunked_decode)
        cfg_off = GenerationConfig(prompt="test", chunked_decode=False)
        self.assertFalse(cfg_off.chunked_decode)

    def test_seed_resolution(self):
        cfg = GenerationConfig(prompt="rock", seed=-1)
        resolved = cfg.resolve_seed()
        self.assertGreaterEqual(resolved, 0)

        cfg_fixed = GenerationConfig(prompt="rock", seed=42)
        self.assertEqual(cfg_fixed.resolve_seed(), 42)


class TestGenerationResult(unittest.TestCase):
    """Test GenerationResult namedtuple and tuple unpacking."""

    def test_result_unpacking(self):
        res = GenerationResult(
            output_path="outputs/test.wav",
            status_message="Generated 15s in 2s",
            duration=15.0,
            elapsed=2.0,
            speed=4.0,
            seed=123,
        )
        self.assertEqual(res.output_path, "outputs/test.wav")
        self.assertEqual(res.duration, 15.0)

        # Verify backwards-compatible tuple unpacking
        path, status = res
        self.assertEqual(path, "outputs/test.wav")
        self.assertEqual(status, "Generated 15s in 2s")


class TestParseCfgSweep(unittest.TestCase):
    """Test parse_cfg_sweep parsing and validation."""

    def test_default_sweep(self):
        self.assertEqual(parse_cfg_sweep(""), [1.0, 1.5, 2.0, 3.0])
        self.assertEqual(parse_cfg_sweep("   "), [1.0, 1.5, 2.0, 3.0])

    def test_custom_sweep(self):
        self.assertEqual(parse_cfg_sweep("1.0, 2.5, 4.0, 6.0"), [1.0, 2.5, 4.0, 6.0])

    def test_max_five_values(self):
        self.assertEqual(parse_cfg_sweep("1, 2, 3, 4, 5, 6"), [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_invalid_tokens_ignored(self):
        self.assertEqual(parse_cfg_sweep("1.0, abc, 2.5, -1, 3.0"), [1.0, 2.5, 3.0])


class TestValidateCfgSweep(unittest.TestCase):
    """Test validate_cfg_sweep for strict user input validation."""

    def test_valid_sweeps(self):
        valid, vals, msg = validate_cfg_sweep("1.0, 2.0")
        self.assertTrue(valid)
        self.assertEqual(vals, [1.0, 2.0])

        valid, vals, msg = validate_cfg_sweep("1.0, 1.5, 2.0, 3.0, 4.5")
        self.assertTrue(valid)
        self.assertEqual(len(vals), 5)
        self.assertIn("Valid", msg)

    def test_empty_or_whitespace(self):
        valid, vals, msg = validate_cfg_sweep("")
        self.assertFalse(valid)
        self.assertEqual(vals, [])
        self.assertIn("Please enter 2 to 5 numbers", msg)

        valid, vals, msg = validate_cfg_sweep("   ,   ")
        self.assertFalse(valid)

    def test_too_few_values(self):
        valid, vals, msg = validate_cfg_sweep("2.5")
        self.assertFalse(valid)
        self.assertEqual(vals, [2.5])
        self.assertIn("Too few values", msg)

    def test_too_many_values(self):
        valid, vals, msg = validate_cfg_sweep("1.0, 2.0, 3.0, 4.0, 5.0, 6.0")
        self.assertFalse(valid)
        self.assertEqual(len(vals), 6)
        self.assertIn("Too many values", msg)

    def test_out_of_bounds_values(self):
        valid, vals, msg = validate_cfg_sweep("0.5, 2.0")
        self.assertFalse(valid)
        self.assertIn("out of range", msg)

        valid, vals, msg = validate_cfg_sweep("1.0, 16.0")
        self.assertFalse(valid)
        self.assertIn("out of range", msg)

    def test_non_numeric_tokens(self):
        valid, vals, msg = validate_cfg_sweep("1.0, abc, 2.0")
        self.assertFalse(valid)
        self.assertIn("Invalid numeric value", msg)
        self.assertIn("'abc'", msg)

    def test_trailing_leading_commas_and_spaces(self):
        valid, vals, msg = validate_cfg_sweep(" , 1.0, 2.5 , 3.0 , ")
        self.assertTrue(valid)
        self.assertEqual(vals, [1.0, 2.5, 3.0])


class TestMetadataAndConfig(unittest.TestCase):
    """Test metadata config flag and RIFF INFO audio metadata roundtrip."""

    def test_embed_metadata_default_true(self):
        cfg = GenerationConfig(prompt="test")
        self.assertTrue(cfg.embed_metadata)

    def test_embed_metadata_can_be_disabled(self):
        cfg = GenerationConfig(prompt="test", embed_metadata=False)
        self.assertFalse(cfg.embed_metadata)

    def test_metadata_roundtrip(self):
        import json
        import tempfile
        import numpy as np
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            meta = {
                "model": "small-music",
                "prompt": "synthwave beat",
                "negative_prompt": "",
                "duration": 5.0,
                "steps": 8,
                "cfg_scale": 1.5,
                "seed": 123456,
            }
            with sf.SoundFile(
                tmp_path, mode="w", samplerate=44100, channels=2, subtype="PCM_16"
            ) as f:
                f.comment = json.dumps(meta)
                f.title = "synthwave beat"
                f.artist = "Stable Audio Lab"
                f.write(np.zeros((4410, 2), dtype=np.float32))

            with sf.SoundFile(tmp_path) as f:
                self.assertEqual(f.title, "synthwave beat")
                self.assertEqual(f.artist, "Stable Audio Lab")
                loaded = json.loads(f.comment)
                self.assertEqual(loaded["seed"], 123456)
                self.assertEqual(loaded["cfg_scale"], 1.5)
                self.assertEqual(loaded["model"], "small-music")
        finally:
            import os

            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestExceptions(unittest.TestCase):
    """Test domain exception hierarchy."""

    def test_hierarchy(self):
        self.assertTrue(issubclass(ModelNotFoundError, StableAudioError))
        self.assertTrue(issubclass(GenerationError, StableAudioError))
        self.assertTrue(issubclass(GenerationCancelledError, StableAudioError))
        self.assertTrue(issubclass(ModelNotFoundError, ValueError))
        self.assertTrue(issubclass(GenerationError, ValueError))


class TestGenerationPlan(unittest.TestCase):
    """Test UI generation-plan validation for Single, CFG Sweep, and Seed Batch."""

    @staticmethod
    def _plan(**overrides):
        from app import _build_generation_plan

        kwargs = dict(
            model_name="small-sfx",
            prompt="ocean waves",
            negative_prompt="",
            duration=5.0,
            steps=8,
            cfg=1.0,
            cfg_sweep_text="1.0, 2.0, 3.0",
            is_sweep="CFG Sweep",
            embed_metadata=False,
            seed=42,
        )
        kwargs.update(overrides)
        return _build_generation_plan(**kwargs)

    def test_invalid_sweep_is_rejected(self):
        import gradio as gr

        with self.assertRaises(gr.Error) as ctx:
            self._plan(cfg_sweep_text="1.0")
        self.assertIn("Invalid CFG sweep input", str(ctx.exception))

    def test_empty_prompt_is_rejected(self):
        import gradio as gr

        with self.assertRaises(gr.Error) as ctx:
            self._plan(prompt="   ")
        self.assertIn("Prompt cannot be empty", str(ctx.exception))

    def test_valid_cfg_sweep_plan(self):
        plan = self._plan()
        self.assertEqual(plan["mode"], "CFG Sweep")
        self.assertEqual(len(plan["configs"]), 3)
        self.assertEqual(plan["labels"], ["CFG 1.0", "CFG 2.0", "CFG 3.0"])
        self.assertEqual({c["seed"] for c in plan["configs"]}, {42})
        self.assertEqual([c["cfg_scale"] for c in plan["configs"]], [1.0, 2.0, 3.0])

    def test_seed_batch_plan_and_audio_mode_validation(self):
        import gradio as gr

        with self.assertRaises(gr.Error):
            self._plan(
                is_sweep="Single",
                audio_mode="Audio-to-Audio (Remix)",
                source_audio=None,
            )

        plan = self._plan(
            is_sweep="Seed Batch",
            cfg=1.5,
            cfg_sweep_text="1.0, 2.0",
            seed=100,
            seed_batch_count=3,
        )
        self.assertEqual(plan["mode"], "Seed Batch")
        self.assertEqual([c["seed"] for c in plan["configs"]], [100, 101, 102])
        self.assertEqual([c["cfg_scale"] for c in plan["configs"]], [1.5, 1.5, 1.5])
        self.assertEqual(plan["labels"], ["Seed 100", "Seed 101", "Seed 102"])
        self.assertEqual(plan["last_seed"], 100)
        self.assertIn("Completed Seed Batch: 3 variations", plan["summary_msg"])


class TestRobustnessAndCancellation(unittest.TestCase):
    """Test model unloading, cancellation, heartbeat, thread-safe progress, and OOM recovery."""

    def tearDown(self):
        _MODEL_CACHE.clear()

    def test_unload_model_clears_cache(self):
        self.assertIsNone(get_loaded_model_name())
        _MODEL_CACHE["dummy"] = object()
        self.assertEqual(get_loaded_model_name(), "dummy")
        evicted = unload_model()
        self.assertEqual(evicted, "dummy")
        self.assertEqual(len(_MODEL_CACHE), 0)
        self.assertIsNone(get_loaded_model_name())
        self.assertIsNone(unload_model())

    def test_unload_model_raises_when_inference_locked(self):
        _INFERENCE_LOCK.acquire()
        try:
            with self.assertRaises(GenerationError):
                unload_model()
        finally:
            _INFERENCE_LOCK.release()

    def test_read_wav_metadata_and_list_recent_outputs(self):
        import json
        import os
        import tempfile
        import time
        import numpy as np
        import soundfile as sf

        self.assertIsNone(read_wav_metadata("nonexistent_file_12345.wav"))
        self.assertEqual(list_recent_outputs("nonexistent_dir_12345"), [])

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav1 = os.path.join(tmp_dir, "older_no_meta.wav")
            wav2 = os.path.join(tmp_dir, "newer_with_meta.wav")

            with sf.SoundFile(
                wav1, mode="w", samplerate=44100, channels=2, subtype="PCM_16"
            ) as f:
                f.write(np.zeros((4410, 2), dtype=np.float32))

            time.sleep(0.05)

            meta = {
                "model": "medium",
                "prompt": "cinematic strings",
                "negative_prompt": "distortion",
                "duration": 30.0,
                "steps": 8,
                "cfg_scale": 2.0,
                "seed": 999,
            }
            with sf.SoundFile(
                wav2, mode="w", samplerate=44100, channels=2, subtype="PCM_16"
            ) as f:
                f.comment = json.dumps(meta)
                f.write(np.zeros((4410, 2), dtype=np.float32))

            self.assertIsNone(read_wav_metadata(wav1))
            parsed = read_wav_metadata(wav2)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["model"], "medium")
            self.assertEqual(parsed["seed"], 999)

            records = list_recent_outputs(tmp_dir, limit=10)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["filename"], "newer_with_meta.wav")
            self.assertTrue(records[0]["has_metadata"])
            self.assertEqual(records[0]["prompt"], "cinematic strings")
            self.assertEqual(records[1]["filename"], "older_no_meta.wav")
            self.assertFalse(records[1]["has_metadata"])

    def test_generate_audio_cancelled_releases_lock(self):
        import threading

        cancel_event = threading.Event()
        cancel_event.set()
        with self.assertRaises(GenerationCancelledError):
            generate_audio(
                model_name="small-sfx",
                prompt="ocean waves",
                duration=5.0,
                steps=4,
                cancel_event=cancel_event,
            )
        # Lock must remain unheld after cancellation
        acquired = _INFERENCE_LOCK.acquire(blocking=False)
        self.assertTrue(acquired)
        _INFERENCE_LOCK.release()

    def test_job_cancel_events_are_isolated(self):
        from app import _create_job_event, _drop_job_event, _get_job_event

        job_a = _create_job_event()
        job_b = _create_job_event()
        try:
            event_a = _get_job_event(job_a)
            event_b = _get_job_event(job_b)
            self.assertIsNot(event_a, event_b)
            event_a.set()
            self.assertTrue(_get_job_event(job_a).is_set())
            self.assertFalse(_get_job_event(job_b).is_set())
        finally:
            _drop_job_event(job_a)
            _drop_job_event(job_b)
        # Missing job ids fall back to a fresh, unset event.
        self.assertFalse(_get_job_event(job_a).is_set())

    def test_run_job_blocking_cancellation(self):
        import threading
        import time
        from unittest.mock import patch
        from app import _run_job_blocking

        cancel_event = threading.Event()

        def blocking_generate_audio(
            config, progress=None, status_callback=None, cancel_event=None
        ):
            while not cancel_event.is_set():
                time.sleep(0.02)
            raise GenerationCancelledError("Generation cancelled.")

        def trigger_cancel():
            time.sleep(0.1)
            cancel_event.set()

        cancel_thread = threading.Thread(target=trigger_cancel, daemon=True)
        cancel_thread.start()
        with patch("app.generate_audio", side_effect=blocking_generate_audio):
            kind, payload, _ = _run_job_blocking(
                {
                    "model_name": "small-sfx",
                    "prompt": "ocean waves",
                    "duration": 5.0,
                    "steps": 4,
                },
                None,
                [],
                cancel_event,
            )
        self.assertEqual(kind, "cancelled")
        self.assertIsNone(payload)

    def test_format_slot_error_oom_and_memory_error_recovery(self):
        import torch
        from app import _format_slot_error

        for exc_cls, expected_text in (
            (torch.cuda.OutOfMemoryError, "GPU out of memory"),
            (MemoryError, "System RAM exhausted"),
        ):
            _MODEL_CACHE["dummy"] = object()
            toast_msg, full_log = _format_slot_error(
                exc_cls("out of memory"), 5.0, "small-sfx", ["[load] working..."]
            )
            self.assertIn(expected_text, toast_msg)
            self.assertIn(expected_text, full_log)
            self.assertEqual(len(_MODEL_CACHE), 0)

    def test_generation_config_audio_and_postproc_validation(self):
        import os
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            GenerationConfig(
                prompt="lo-fi remix", init_audio_path=tmp_path, init_noise_level=0.6
            ).validate()
            GenerationConfig(
                prompt="fill gap",
                inpaint_audio_path=tmp_path,
                inpaint_start=1.0,
                inpaint_end=4.0,
            ).validate()

            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="both",
                    init_audio_path=tmp_path,
                    inpaint_audio_path=tmp_path,
                    inpaint_start=1.0,
                    inpaint_end=2.0,
                ).validate()

            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="remix", init_audio_path=tmp_path, init_noise_level=0.0
                ).validate()
            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="remix", init_audio_path=tmp_path, init_noise_level=1.5
                ).validate()

            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="inpaint",
                    inpaint_audio_path=tmp_path,
                    inpaint_start=5.0,
                    inpaint_end=3.0,
                ).validate()
            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="inpaint",
                    duration=4.0,
                    inpaint_audio_path=tmp_path,
                    inpaint_start=4.0,
                    inpaint_end=6.0,
                ).validate()

            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="remix", init_audio_path="does_not_exist_12345.wav"
                ).validate()

            with self.assertRaises(GenerationError):
                GenerationConfig(prompt="fade", fade_out_seconds=-1.0).validate()

            with self.assertRaises(GenerationError):
                GenerationConfig(
                    prompt="inpaint past duration",
                    duration=3.0,
                    inpaint_audio_path=tmp_path,
                    inpaint_start=1.0,
                    inpaint_end=4.0,
                ).validate()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_generation_config_duration_and_finite_validation(self):
        GenerationConfig(
            prompt="max small", model_name="small-music", duration=120.0
        ).validate()
        GenerationConfig(
            prompt="max medium", model_name="medium", duration=380.0
        ).validate()

        for cfg in (
            GenerationConfig(
                prompt="too long small", model_name="small-music", duration=120.5
            ),
            GenerationConfig(
                prompt="too long sfx", model_name="small-sfx", duration=121.0
            ),
            GenerationConfig(
                prompt="too long medium", model_name="medium", duration=381.0
            ),
            GenerationConfig(prompt="nan duration", duration=float("nan")),
            GenerationConfig(prompt="inf duration", duration=float("inf")),
            GenerationConfig(prompt="inf cfg", cfg_scale=float("inf")),
            GenerationConfig(prompt="nan fade", fade_out_seconds=float("nan")),
            GenerationConfig(prompt="nan noise", init_noise_level=float("nan")),
        ):
            with self.assertRaises(GenerationError):
                cfg.validate()

    def test_default_output_dir_and_unique_output_paths(self):
        import tempfile
        from pathlib import Path
        from core.outputs import DEFAULT_OUTPUT_DIR, build_output_path

        project_root = Path(__file__).resolve().parents[1]
        self.assertTrue(DEFAULT_OUTPUT_DIR.is_absolute())
        self.assertEqual(DEFAULT_OUTPUT_DIR, project_root / "outputs")

        with tempfile.TemporaryDirectory() as tmp_dir:
            first = build_output_path(tmp_dir, "small-sfx", "sword clash", 1.0, 42)
            self.assertIn("seed42", first.name)
            self.assertIn("sword_clash", first.name)
            first.write_bytes(b"RIFF")
            second = build_output_path(tmp_dir, "small-sfx", "sword clash", 1.0, 42)
            self.assertNotEqual(first, second)
            self.assertTrue(second.name.endswith("_2.wav"))

    def test_model_files_include_tokenizer_assets(self):
        from core.storage import MODEL_FILES

        for required in (
            "model_config.json",
            "model.safetensors",
            "t5gemma-b-b-ul2/config.json",
            "t5gemma-b-b-ul2/model.safetensors",
            "t5gemma-b-b-ul2/special_tokens_map.json",
            "t5gemma-b-b-ul2/tokenizer.json",
            "t5gemma-b-b-ul2/tokenizer_config.json",
        ):
            self.assertIn(required, MODEL_FILES)

    def test_preload_model_holds_inference_lock(self):
        import core.engine as engine

        calls = []

        def fake_load(model_name, **kwargs):
            calls.append((model_name, engine._INFERENCE_LOCK.locked()))
            return "loaded-model"

        with self.assertRaises(GenerationCancelledError):
            engine.preload_model("small-sfx", cancel_event=_make_set_event())

        from unittest.mock import patch

        with patch.object(engine, "load_model", side_effect=fake_load):
            result = engine.preload_model("small-sfx")
        self.assertEqual(result, "loaded-model")
        self.assertEqual(calls, [("small-sfx", True)])
        self.assertFalse(engine._INFERENCE_LOCK.locked())

    def test_lazy_core_and_mcp_imports_do_not_load_torch(self):
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys, core, mcp_server; "
            "assert 'torch' not in sys.modules, 'torch loaded eagerly'; "
            "assert 'transformers' not in sys.modules, 'transformers loaded eagerly'; "
            "print('lazy-ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("lazy-ok", result.stdout)

    def test_mcp_tool_errors_are_actionable(self):
        from mcp.server.mcpserver.exceptions import ToolError
        import mcp_server

        with self.assertRaises(ToolError) as ctx:
            mcp_server.generate_audio_tool(prompt="   ")
        self.assertIn("Please enter a text prompt", str(ctx.exception))

        with self.assertRaises(ToolError) as ctx:
            mcp_server.generate_audio_tool(prompt="rain", model="bogus")
        self.assertIn("Unknown model", str(ctx.exception))

    def test_mcp_generate_sfx_tool_uses_medium_and_prefix(self):
        import tempfile
        from unittest.mock import patch
        import mcp_server

        captured = []

        def fake_generate_audio(config=None, **kwargs):
            captured.append(config)
            return GenerationResult(
                output_path=str(config.output_path),
                status_message="ok",
                duration=2.0,
                elapsed=0.1,
                speed=1.0,
                seed=config.seed,
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = str(__import__("pathlib").Path(tmp_dir) / "sfx.wav")
            with patch("core.engine.generate_audio", side_effect=fake_generate_audio):
                result = mcp_server.generate_sfx_tool(
                    prompt="heavy sword clash", duration=2.0, output=out_path, seed=7
                )
                result_prefixed = mcp_server.generate_sfx_tool(
                    prompt="TrackType: SFX, explicit prefix",
                    negative_prompt="",
                    output=out_path,
                )

        self.assertTrue(result["ok"])
        self.assertEqual(result["model"], "medium")
        self.assertEqual(
            result["output_path"], str(__import__("pathlib").Path(out_path).resolve())
        )
        self.assertEqual(captured[0].model_name, "medium")
        self.assertEqual(captured[0].prompt, "TrackType: SFX, heavy sword clash")
        self.assertEqual(
            captured[0].negative_prompt, "music, melody, singing, speech, vocals"
        )
        self.assertEqual(captured[1].prompt, "TrackType: SFX, explicit prefix")
        self.assertEqual(captured[1].negative_prompt, "")

    def test_apply_post_processing_normalize_and_fade(self):
        import numpy as np

        sr = 1000
        audio = np.full((2000, 2), 0.25, dtype=np.float32)
        processed = apply_post_processing(
            audio, sample_rate=sr, normalize=True, fade_out_seconds=1.0
        )
        expected_peak = 10.0 ** (-1.0 / 20.0)
        self.assertAlmostEqual(
            float(np.max(np.abs(processed))), expected_peak, places=4
        )
        self.assertAlmostEqual(float(np.abs(processed[-1, 0])), 0.0, places=5)

        silent = np.zeros((1000, 2), dtype=np.float32)
        silent_out = apply_post_processing(
            silent, sample_rate=sr, normalize=True, fade_out_seconds=0.5
        )
        self.assertTrue(np.all(np.isfinite(silent_out)))
        self.assertEqual(float(np.max(np.abs(silent_out))), 0.0)

    def test_delete_output_file_safety(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = os.path.join(tmp_dir, "sample.wav")
            txt_path = os.path.join(tmp_dir, "notes.txt")
            with open(wav_path, "wb") as f:
                f.write(b"RIFF")
            with open(txt_path, "wb") as f:
                f.write(b"hi")

            self.assertTrue(delete_output_file(wav_path, output_dir=tmp_dir))
            self.assertFalse(os.path.exists(wav_path))
            self.assertFalse(delete_output_file(wav_path, output_dir=tmp_dir))

            with self.assertRaises(GenerationError):
                delete_output_file(txt_path, output_dir=tmp_dir)
            with self.assertRaises(GenerationError):
                delete_output_file(
                    os.path.join(tmp_dir, "..", "outside.wav"), output_dir=tmp_dir
                )

    def test_accordion_label_helpers(self):
        from app import (
            AUDIO_ACCORDION_LABEL,
            POSTPROC_ACCORDION_LABEL,
            audio_accordion_label,
            postproc_accordion_label,
        )

        self.assertEqual(audio_accordion_label("Off"), AUDIO_ACCORDION_LABEL)
        self.assertIn("Remix active", audio_accordion_label("Audio-to-Audio (Remix)"))
        self.assertIn("Inpainting active", audio_accordion_label("Inpainting"))
        self.assertEqual(
            postproc_accordion_label(True, False, 0.0), POSTPROC_ACCORDION_LABEL
        )
        summary = postproc_accordion_label(False, True, 1.5)
        self.assertIn("Normalize", summary)
        self.assertIn("Fade 1.5s", summary)
        self.assertIn("Metadata off", summary)

    def test_app_per_slot_progress_targets(self):
        import inspect
        import gradio as gr
        from app import create_app

        demo = create_app()
        progress_deps = [
            d
            for d in demo.fns.values()
            if getattr(d, "show_progress", None) == "full"
            and getattr(d, "show_progress_on", None)
        ]
        # 3 model tabs * (1 model banner load + 1 single audio slot + 5 sweep audio slots) = 21 targets
        self.assertEqual(len(progress_deps), 21)
        audio_targets = 0
        banner_targets = 0
        for dep in progress_deps:
            targets = dep.show_progress_on
            self.assertEqual(len(targets), 1)
            if isinstance(targets[0], gr.Audio):
                audio_targets += 1
            elif isinstance(targets[0], gr.Markdown):
                banner_targets += 1
            else:
                self.fail(f"Unexpected progress target type: {type(targets[0])}")
            # Direct return functions (non-generators) prevent intermediate yields from resetting gr.Progress
            self.assertFalse(inspect.isgeneratorfunction(dep.fn))
        self.assertEqual(audio_targets, 18)
        self.assertEqual(banner_targets, 3)

    def test_run_load_blocking_and_skip_cached(self):
        import threading
        from unittest.mock import patch
        import gradio as gr
        from app import _LIVE_LOGS, _format_live_logs, _run_load_blocking, create_app

        progress_calls = []

        def fake_progress(val, desc=None, unit=None):
            progress_calls.append((val, desc, unit))

        def fake_load_model(
            model_name, progress=None, status_callback=None, cancel_event=None
        ):
            if status_callback:
                status_callback("[load] [1/4] Building...")
            if progress:
                progress((1, 4), desc="[load] [1/4] Building...", unit="stage")
                progress((4, 4), desc="[load] [4/4] Ready.", unit="stage")
            return object()

        logs = ["Initializing medium..."]
        _LIVE_LOGS.pop("load-tab", None)
        with patch("app.preload_model", side_effect=fake_load_model):
            kind, payload, display_text = _run_load_blocking(
                "medium",
                fake_progress,
                logs,
                threading.Event(),
                init_msg="Initializing medium...",
                live_log_key="load-tab",
            )

        self.assertEqual(kind, "done")
        self.assertEqual(payload, "medium")
        self.assertIn("[load] [1/4] Building...", display_text)
        self.assertNotIn("Initializing medium...", display_text)
        self.assertIn(((4, 4), "[load] [4/4] Ready.", "stage"), progress_calls)
        self.assertIn("[load] [1/4] Building...", _format_live_logs("load-tab"))
        _LIVE_LOGS.pop("load-tab", None)

        # Verify ensure_model_loaded skips instantaneously when model is already cached in VRAM
        demo = create_app()
        load_deps = [
            d
            for d in demo.fns.values()
            if getattr(d, "show_progress", None) == "full"
            and getattr(d, "show_progress_on", None)
            and isinstance(d.show_progress_on[0], gr.Markdown)
        ]
        self.assertEqual(len(load_deps), 3)
        with patch("app.get_loaded_model_name", return_value="small-music"):
            small_music_loader = load_deps[0].fn
            res = small_music_loader(
                {"model_name": "small-music", "configs": []}, ["Initializing..."]
            )
            self.assertEqual(len(res), 6)
            self.assertTrue(all(x == gr.skip() for x in res))

    def test_run_job_blocking_routes_progress_and_heartbeat(self):
        import threading
        import time
        from unittest.mock import patch
        from app import _LIVE_LOGS, _format_live_logs, _run_job_blocking

        progress_calls = []

        def fake_progress(val, desc=None, unit=None):
            progress_calls.append((val, desc, unit))

        def fake_generate_audio(
            config, progress=None, status_callback=None, cancel_event=None
        ):
            if status_callback:
                status_callback("[load] [1/4] Building...")
            if progress:
                progress((1, 4), desc="Building...", unit="stage")
            time.sleep(2.2)
            if progress:
                progress((1, 2), desc="Sampling · 2.0 st/s (ETA: 1s)", unit="steps")
                progress((2, 2), desc="Sampling · 2.0 st/s (ETA: 0s)", unit="steps")
            return GenerationResult(
                output_path="outputs/ok.wav",
                status_message="done",
                duration=5.0,
                elapsed=2.2,
                speed=4.0,
                seed=42,
            )

        logs = []
        _LIVE_LOGS.pop("test-tab", None)
        with patch("app.generate_audio", side_effect=fake_generate_audio):
            kind, payload, _ = _run_job_blocking(
                {
                    "model_name": "small-sfx",
                    "prompt": "waves",
                    "duration": 5.0,
                    "steps": 2,
                },
                fake_progress,
                logs,
                threading.Event(),
                live_log_key="test-tab",
            )

        self.assertEqual(kind, "done")
        self.assertEqual(payload.output_path, "outputs/ok.wav")
        self.assertTrue(
            any(
                val == (0, None)
                and "Building..." in (desc or "")
                and "s)" in (desc or "")
                for val, desc, _ in progress_calls
            )
        )
        self.assertIn(
            ((1, 2), "Sampling · 2.0 st/s (ETA: 1s)", "steps"), progress_calls
        )
        self.assertIn(
            ((2, 2), "Sampling · 2.0 st/s (ETA: 0s)", "steps"), progress_calls
        )
        self.assertIn("[load] [1/4] Building...", _format_live_logs("test-tab"))
        _LIVE_LOGS.pop("test-tab", None)

    def test_read_playhead_js_helper(self):
        from app import _read_playhead_js, _render_inpaint_range_html

        js_code = _read_playhead_js(
            "source-audio-small-music", "small-music", is_end=True
        )
        self.assertIn("source-audio-small-music", js_code)
        self.assertIn("time#time", js_code)
        self.assertLess(js_code.index("time#time"), js_code.index("currentTime"))
        self.assertIn("dual-range-end", js_code)

        html = _render_inpaint_range_html("small-music", 30.0, 2.5, 8.0)
        self.assertIn('data-tab="small-music"', html)
        self.assertIn('data-max="30.0"', html)
        self.assertIn("0:02.5 – 0:08.0 · 5.5s", html)
        self.assertIn("<span>0:00</span>", html)
        self.assertIn("<span>0:15</span>", html)
        self.assertIn("<span>0:30</span>", html)
        self.assertIn('class="dual-range-input dual-range-start"', html)
        self.assertIn('class="dual-range-input dual-range-end"', html)

    def test_mcp_and_download_models_helpers(self):
        import download_models
        import mcp_server

        args = download_models.parse_args(["--models", "small-sfx", "--force"])
        self.assertEqual(args.models, ["small-sfx"])
        self.assertTrue(args.force)

        alias_args = download_models.parse_args(["--model", "medium"])
        self.assertEqual(alias_args.models, ["medium"])
        self.assertTrue(download_models.parse_args(["--status"]).status)

        models_info = mcp_server.list_models_tool()
        self.assertIn("loaded_model", models_info)
        self.assertEqual(len(models_info["models"]), 3)
        self.assertTrue(all(m.get("recommended_use") for m in models_info["models"]))
        medium_info = next(m for m in models_info["models"] if m["name"] == "medium")
        self.assertIn("recommended", medium_info["recommended_use"].lower())

        unload_res = mcp_server.unload_model_tool()
        self.assertIn("status", unload_res)

        recent = mcp_server.list_recent_outputs_tool(limit=5)
        self.assertIsInstance(recent, list)

    def test_format_tqdm_stats_matches_terminal_units(self):
        from core.engine import _format_tqdm_stats

        slow = _format_tqdm_stats(
            {"elapsed": 56.0, "rate": 1.0 / 11.36}, current=5, total_steps=16
        )
        self.assertEqual(slow, "[00:56<02:04, 11.36s/step]")

        fast = _format_tqdm_stats(
            {"elapsed": 2.0, "rate": 2.5}, current=5, total_steps=10
        )
        self.assertEqual(fast, "[00:02<00:02, 2.50step/s]")

        initial = _format_tqdm_stats(
            {"elapsed": 0.0, "rate": None}, current=1, total_steps=16
        )
        self.assertEqual(initial, "")


if __name__ == "__main__":
    unittest.main()
