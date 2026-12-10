import queue
from types import SimpleNamespace
import numpy as np

from sandbox.asr.whisper_transcriber import WhisperTranscriber, is_hallucinated_transcript
from sandbox.audio.microphone import MicrophoneInput


class _FakeModel:
    def __init__(self, segments):
        self._segments = segments
        self.calls = 0

    def transcribe(self, *args, **kwargs):
        self.calls += 1
        return list(self._segments), {}


def _make_transcriber(segments) -> WhisperTranscriber:
    obj = WhisperTranscriber.__new__(WhisperTranscriber)
    obj.model_size = "base.en"
    obj.device = "cpu"
    obj.compute_type = "int8"
    obj.sample_rate = 16000
    obj.device_index = 1
    obj.initial_prompt = "JoJo, Gyro Zeppeli, Steel Ball, H2O, CO2, Saturn, DNA."
    obj.model = _FakeModel(segments)
    obj.is_transcribing = False
    obj.thread = None
    obj.audio_buffer = np.array([], dtype=np.float32)
    obj.max_window_seconds = 12.0
    obj.transcribe_interval = 0.5
    obj.last_transcribe_time = 0.0
    obj.silence_threshold = 0.015
    obj.noise_floor_rms = 0.004
    obj.silence_duration = 0.0
    obj.max_silence = 0.45
    obj.preroll_seconds = 0.35
    obj.min_window_duration = 0.5
    obj.min_speech_duration = 0.18
    obj.min_onset_frames = 3
    obj._onset_frames = 0
    obj._preroll_buffer = np.array([], dtype=np.float32)
    obj._in_speech = False
    obj._speech_duration = 0.0
    obj._dc_offset = 0.0
    obj._dc_initialized = False
    obj._last_rms = 0.0
    obj._last_queue_depth = 0
    obj._rejected_hallucinations = 0
    return obj


def test_hallucination_phrase_and_prompt_echo_filter():
    prompt = (
        "Magic Mirror AR commands: display, show me, create, "
        "JoJo, Gyro Zeppeli, Steel Ball, Steel Ball Run."
    )
    assert is_hallucinated_transcript("Thank you.", prompt) is True
    assert is_hallucinated_transcript("Thanks for watching.", prompt) is True
    assert is_hallucinated_transcript("you", prompt) is True
    assert is_hallucinated_transcript("yeah yeah yeah", prompt) is True
    assert is_hallucinated_transcript("Magic Mirror AR commands display show me", prompt) is True
    assert is_hallucinated_transcript("Gyro Zeppeli", prompt) is False
    assert is_hallucinated_transcript("Steel Ball", prompt) is False
    assert is_hallucinated_transcript("Show me Saturn", prompt) is False


def test_segment_confidence_filtering_rejects_noise_segments():
    noisy_seg = SimpleNamespace(
        text="Thank you.",
        no_speech_prob=0.82,
        avg_logprob=-1.35,
        compression_ratio=1.1,
    )
    t = _make_transcriber([noisy_seg])
    audio = np.ones(16000, dtype=np.float32) * 0.05
    text, _ = t.transcribe(audio)
    assert text == ""
    assert t._rejected_hallucinations >= 1


def test_valid_speech_segment_passes_filtering():
    good_seg = SimpleNamespace(
        text="Show me an apple",
        no_speech_prob=0.04,
        avg_logprob=-0.22,
        compression_ratio=1.2,
    )
    t = _make_transcriber([good_seg])
    audio = np.ones(16000, dtype=np.float32) * 0.15
    text, _ = t.transcribe(audio)
    assert text == "Show me an apple"


def test_microphone_queue_is_bounded_and_drains():
    mic = MicrophoneInput(max_queue_size=4)
    for i in range(10):
        if mic.audio_queue.full():
            mic.audio_queue.get_nowait()
        mic.audio_queue.put_nowait((bytes([i]), float(i)))
    assert mic.audio_queue.qsize() == 4
    dropped = mic.drain_queue()
    assert dropped == 4
    assert mic.audio_queue.empty()
