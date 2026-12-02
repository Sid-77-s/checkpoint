"""Milestone M1 tests for WhisperTranscriber & config CUDA/prompt defaults."""
import importlib
import queue
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent  # sandbox
_PARENT = _ROOT.parent  # nlp
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from asr.whisper_transcriber import WhisperTranscriber


def _pcm_from_float(arr: np.ndarray) -> bytes:
    clipped = np.clip(arr, -0.9999, 0.9999)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def test_preroll_preserves_speech_onset_after_leading_silence():
    """Pre-roll + IDLE/SPEAKING state machine must preserve speech onset after silence."""
    with patch("asr.whisper_transcriber.WhisperModel") as mock_whisper_cls:
        mock_model = MagicMock()
        mock_whisper_cls.return_value = mock_model

        final_event = threading.Event()
        captured = []

        def fake_transcribe(audio, **kwargs):
            captured.append((len(audio), kwargs.get("beam_size")))
            seg = MagicMock()
            seg.text = "display animal"
            if kwargs.get("beam_size") == 5:
                final_event.set()
            return [seg], None

        mock_model.transcribe.side_effect = fake_transcribe

        transcriber = WhisperTranscriber(model_size="base.en", device="cpu", compute_type="int8")
        transcriber.silence_threshold = 0.01
        transcriber.transcribe_interval = 10.0  # force finalization test without partials
        transcriber.max_silence = 0.45

        audio_queue = queue.Queue()
        text_queue = queue.Queue()

        sr = 16000
        chunk_len = 1600  # 0.1s per chunk
        rng = np.random.default_rng(42)

        # 0.6s low noise (rms ~ 0.001 < 0.01)
        for _ in range(6):
            noise = rng.normal(0.0, 0.001, size=chunk_len).astype(np.float32)
            audio_queue.put((_pcm_from_float(noise), None))

        # 0.2s soft onset (rms ~ 0.015 >= 0.01) — full-buffer RMS would be < 0.01!
        for _ in range(2):
            onset = rng.normal(0.0, 0.015, size=chunk_len).astype(np.float32)
            audio_queue.put((_pcm_from_float(onset), None))

        # 0.6s main speech (rms ~ 0.08)
        for _ in range(6):
            speech = rng.normal(0.0, 0.08, size=chunk_len).astype(np.float32)
            audio_queue.put((_pcm_from_float(speech), None))

        # 0.5s trailing silence (rms ~ 0.001)
        for _ in range(5):
            trail = rng.normal(0.0, 0.001, size=chunk_len).astype(np.float32)
            audio_queue.put((_pcm_from_float(trail), None))

        transcriber.start_transcribing(audio_queue, text_queue)
        assert final_event.wait(timeout=3.0), "Final transcription did not trigger on max_silence"
        transcriber.stop_transcribing()

        beam5_calls = [length for length, beam in captured if beam == 5]
        assert beam5_calls, "Expected final beam_size=5 transcribe call"
        # Should include 0.35s preroll + 0.2s onset + 0.6s speech + 0.5s trailing silence (~1.65s)
        assert beam5_calls[-1] >= int((0.35 + 0.20 + 0.60) * sr)

        msgs = []
        while not text_queue.empty():
            msgs.append(text_queue.get_nowait())
        assert any(m["text"] == "display animal" and m["is_partial"] is False for m in msgs)


def test_final_uses_beam_5_and_partial_uses_beam_1():
    """Streaming partials use beam_size=1; finalized utterances use beam_size=5 and tuned VAD."""
    with patch("asr.whisper_transcriber.WhisperModel") as mock_whisper_cls:
        mock_model = MagicMock()
        mock_whisper_cls.return_value = mock_model

        final_event = threading.Event()
        calls = []

        def fake_transcribe(audio, **kwargs):
            calls.append(dict(kwargs))
            seg = MagicMock()
            seg.text = "display animal"
            if kwargs.get("beam_size") == 5:
                final_event.set()
            return [seg], None

        mock_model.transcribe.side_effect = fake_transcribe

        transcriber = WhisperTranscriber(model_size="base.en", device="cpu", compute_type="int8")
        transcriber.silence_threshold = 0.01
        transcriber.transcribe_interval = 0.1
        transcriber.max_silence = 0.45

        audio_queue = queue.Queue()
        text_queue = queue.Queue()

        chunk_len = 1600  # 0.1s
        t = np.arange(chunk_len, dtype=np.float32) / 16000.0
        tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        for _ in range(8):
            audio_queue.put((_pcm_from_float(tone), None))
        for _ in range(5):
            audio_queue.put((np.zeros(chunk_len, dtype=np.int16).tobytes(), None))

        transcriber.start_transcribing(audio_queue, text_queue)
        assert final_event.wait(timeout=3.0)
        transcriber.stop_transcribing()

        assert any(c.get("beam_size") == 1 for c in calls)
        final_calls = [c for c in calls if c.get("beam_size") == 5]
        assert final_calls
        fc = final_calls[-1]
        assert fc["condition_on_previous_text"] is False
        assert fc["vad_filter"] is True
        assert fc["vad_parameters"]["min_silence_duration_ms"] == 450
        assert fc["vad_parameters"]["speech_pad_ms"] == 250

        msgs = []
        while not text_queue.empty():
            msgs.append(text_queue.get_nowait())
        assert any(m["is_partial"] is True for m in msgs)
        assert any(m["is_partial"] is False for m in msgs)


def test_dc_offset_removal_and_constant_signal_compat():
    """DC-biased silence stays IDLE, transcribe() centers biased waves, constant test signals work."""
    with patch("asr.whisper_transcriber.WhisperModel") as mock_whisper_cls:
        mock_model = MagicMock()
        mock_whisper_cls.return_value = mock_model

        seen_audio = []

        def fake_transcribe(audio, **kwargs):
            seen_audio.append(audio.copy())
            seg = MagicMock()
            seg.text = "ok"
            return [seg], None

        mock_model.transcribe.side_effect = fake_transcribe
        transcriber = WhisperTranscriber(model_size="base.en", device="cpu", compute_type="int8")

        # 1. Noisy silence with +0.05 DC offset should not trigger speech
        audio_queue = queue.Queue()
        text_queue = queue.Queue()
        rng = np.random.default_rng(7)
        for _ in range(15):
            biased_noise = 0.05 + rng.normal(0.0, 0.001, size=1600).astype(np.float32)
            audio_queue.put((_pcm_from_float(biased_noise), None))
        transcriber.transcribe_interval = 0.1
        transcriber.start_transcribing(audio_queue, text_queue)
        time.sleep(0.4)
        transcriber.stop_transcribing()
        assert mock_model.transcribe.call_count == 0

        # 2. Direct transcribe() removes DC offset from non-constant wave
        t = np.arange(16000, dtype=np.float32) / 16000.0
        biased_wave = (0.25 + 0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        transcriber.transcribe(biased_wave, beam_size=5)
        assert abs(float(np.mean(seen_audio[-1]))) < 1e-4

        # 3. Constant synthetic signal (std == 0) is NOT zeroed out
        const_wave = np.full(16000, 0.3, dtype=np.float32)
        transcriber.transcribe(const_wave, beam_size=1)
        assert abs(float(np.mean(seen_audio[-1])) - 0.3) < 1e-5


def test_cuda_fallback_to_cpu_on_init_and_runtime_error():
    """WhisperTranscriber falls back to cpu/int8 on CUDA init or inference failure."""
    # Init fallback
    with patch("asr.whisper_transcriber.WhisperModel") as mock_whisper_cls:
        cpu_model = MagicMock()
        mock_whisper_cls.side_effect = [RuntimeError("CUDA driver unavailable"), cpu_model]

        transcriber = WhisperTranscriber(model_size="base.en", device="cuda", compute_type="int8_float16")
        assert transcriber.device == "cpu"
        assert transcriber.compute_type == "int8"
        assert mock_whisper_cls.call_count == 2

    # Runtime inference fallback
    with patch("asr.whisper_transcriber.WhisperModel") as mock_whisper_cls:
        cuda_model = MagicMock()
        cpu_model = MagicMock()
        cuda_model.transcribe.side_effect = RuntimeError("cublas64_12.dll not found")
        seg = MagicMock()
        seg.text = "display animal"
        cpu_model.transcribe.return_value = ([seg], None)
        mock_whisper_cls.side_effect = [cuda_model, cpu_model]

        transcriber = WhisperTranscriber(model_size="base.en", device="cuda", compute_type="int8_float16")
        text, _ = transcriber.transcribe(np.ones(16000, dtype=np.float32) * 0.1, beam_size=5)
        assert text == "display animal"
        assert transcriber.device == "cpu"
        assert transcriber.compute_type == "int8"


def test_config_cuda_detection_and_command_prompt(monkeypatch):
    """Config auto-selects CUDA when present, falls back cleanly to CPU, and biases AR commands."""
    import sandbox.config as cfg

    monkeypatch.delenv("DEFAULT_WHISPER_DEVICE", raising=False)
    monkeypatch.delenv("DEFAULT_WHISPER_COMPUTE_TYPE", raising=False)
    monkeypatch.delenv("DEFAULT_WHISPER_PROMPT", raising=False)

    with patch("ctranslate2.get_cuda_device_count", return_value=1), patch(
        "ctranslate2.get_supported_compute_types", return_value={"float16", "int8_float16", "int8"}
    ):
        importlib.reload(cfg)
        assert cfg.DEFAULT_WHISPER_DEVICE == "cuda"
        assert cfg.DEFAULT_WHISPER_COMPUTE_TYPE == "int8_float16"

    with patch("ctranslate2.get_cuda_device_count", return_value=0):
        importlib.reload(cfg)
        assert cfg.DEFAULT_WHISPER_DEVICE == "cpu"
        assert cfg.DEFAULT_WHISPER_COMPUTE_TYPE == "int8"

    # Env override to cpu forces int8 when compute type is unspecified
    monkeypatch.setenv("DEFAULT_WHISPER_DEVICE", "cpu")
    with patch("ctranslate2.get_cuda_device_count", return_value=1), patch(
        "ctranslate2.get_supported_compute_types", return_value={"int8_float16", "float16"}
    ):
        importlib.reload(cfg)
        assert cfg.DEFAULT_WHISPER_DEVICE == "cpu"
        assert cfg.DEFAULT_WHISPER_COMPUTE_TYPE == "int8"

    monkeypatch.delenv("DEFAULT_WHISPER_DEVICE", raising=False)
    importlib.reload(cfg)

    prompt_lower = cfg.DEFAULT_WHISPER_PROMPT.lower()
    for token in ("display", "show me", "create", "animal", "dna", "jupiter", "on my hand"):
        assert token in prompt_lower
