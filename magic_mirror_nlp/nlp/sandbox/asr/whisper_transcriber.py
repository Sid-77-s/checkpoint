
from __future__ import annotations

import io
import queue
import re
import struct
import threading
import time
import wave
from typing import Optional
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import sandbox.config as _sandbox_config
from sandbox.config import (
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_MIC_DEVICE_INDEX,
    DEFAULT_WHISPER_PROMPT
)

_NO_SPEECH_MAX_PROB = float(getattr(_sandbox_config, "WHISPER_NO_SPEECH_MAX_PROB", 0.60))
_MIN_AVG_LOGPROB = float(getattr(_sandbox_config, "WHISPER_MIN_AVG_LOGPROB", -0.95))
_MAX_COMPRESSION_RATIO = float(getattr(_sandbox_config, "WHISPER_MAX_COMPRESSION_RATIO", 2.2))
_MAX_UTTERANCE_SECONDS = float(getattr(_sandbox_config, "WHISPER_MAX_UTTERANCE_SECONDS", 12.0))

_PHANTOM_PHRASES = frozenset({
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "thanks for listening",
    "you",
    "you.",
    "bye",
    "bye.",
    "bye-bye",
    "subtitles by",
    "amara.org",
    "transcript",
    "please subscribe",
    "like and subscribe",
})


def is_hallucinated_transcript(text: str, initial_prompt: str = "") -> bool:
    """Return True when Whisper output looks like silence/noise hallucination."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    # Reject bracketed/parenthesized non-speech tags such as "[BLANK_AUDIO]" or "(music)"
    if re.fullmatch(r"(?:\[[^\]]*\]|\([^)]*\)|\s)+", cleaned):
        return True
    # Reject non-ASCII phantom outputs or punctuation-only transcripts (English model)
    if not re.search(r"[a-zA-Z0-9]", cleaned):
        return True
    norm = re.sub(r"[^\w\s]", "", cleaned.casefold()).strip()
    if not norm:
        return True
    if cleaned.casefold() in _PHANTOM_PHRASES or norm in _PHANTOM_PHRASES:
        return True
    words = norm.split()
    # Reject prompt echo (when Whisper repeats tokens directly from initial_prompt)
    if initial_prompt:
        prompt_norm = re.sub(r"[^\w\s]", "", initial_prompt.casefold()).strip()
        if prompt_norm and (norm == prompt_norm or (len(words) >= 4 and norm in prompt_norm)):
            return True
    # Reject 3x+ repeated single word ("yeah yeah yeah", "the the the")
    if len(words) >= 3 and len(set(words)) == 1:
        return True
    return False


_REAL_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
_CACHE_LOCK = threading.Lock()


class WhisperTranscriber:
    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        device: str = DEFAULT_WHISPER_DEVICE,
        compute_type: str = DEFAULT_WHISPER_COMPUTE_TYPE,
        sample_rate: int = 16000,
        device_index: int = DEFAULT_MIC_DEVICE_INDEX,
        initial_prompt: str = DEFAULT_WHISPER_PROMPT
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.sample_rate = sample_rate
        self.device_index = device_index
        self.initial_prompt = initial_prompt

        use_real_cache = getattr(WhisperModel, "__module__", "").startswith("faster_whisper")
        cache_key = (self.model_size, self.device, self.compute_type)

        print(
            f"Loading faster-whisper model "
            f"({self.model_size} on {self.device}, {self.compute_type})..."
        )
        with _CACHE_LOCK:
            if use_real_cache and cache_key in _REAL_MODEL_CACHE:
                self.model = _REAL_MODEL_CACHE[cache_key]
            else:
                try:
                    candidate = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type
                    )
                    # Probe CUDA runtime on constructing thread so missing DLLs never deadlock worker threads
                    if use_real_cache and self.device != "cpu":
                        probe_segs, _ = candidate.transcribe(
                            np.zeros(1600, dtype=np.float32),
                            language="en",
                            beam_size=1,
                            vad_filter=False,
                        )
                        list(probe_segs)
                    self.model = candidate
                    if use_real_cache:
                        _REAL_MODEL_CACHE[cache_key] = candidate
                except Exception as exc:
                    if self.device != "cpu":
                        print(
                            f"[WHISPER] Model init/probe failed on {self.device} ({exc}); "
                            f"falling back to cpu/int8."
                        )
                        self.device = "cpu"
                        self.compute_type = "int8"
                        cpu_key = (self.model_size, "cpu", "int8")
                        if use_real_cache and cpu_key in _REAL_MODEL_CACHE:
                            self.model = _REAL_MODEL_CACHE[cpu_key]
                        else:
                            self.model = WhisperModel(
                                self.model_size,
                                device=self.device,
                                compute_type=self.compute_type
                            )
                            if use_real_cache:
                                _REAL_MODEL_CACHE[cpu_key] = self.model
                    else:
                        raise
        print("faster-whisper model loaded successfully.")

        self.is_transcribing = False
        self.thread = None

        # Audio buffer for the rolling streaming window
        self.audio_buffer = np.array([], dtype=np.float32)
        self.max_window_seconds = _MAX_UTTERANCE_SECONDS
        self.transcribe_interval = 0.5
        self.last_transcribe_time = 0.0

        # Silence & speech onset detection (adaptive noise floor + hysteresis)
        self.silence_threshold = 0.015
        self.noise_floor_rms = 0.004
        self.silence_duration = 0.0
        self.max_silence = 0.45  # seconds of silence before committing buffer
        self.preroll_seconds = 0.35
        self.min_window_duration = 0.5
        self.min_speech_duration = 0.18
        self.min_onset_frames = 3
        self._onset_frames = 0
        self._preroll_buffer = np.array([], dtype=np.float32)
        self._in_speech = False
        self._speech_duration = 0.0
        self._dc_offset = 0.0
        self._dc_initialized = False
        self._last_rms = 0.0
        self._last_queue_depth = 0
        self._rejected_hallucinations = 0
        self._buffer_lock = threading.Lock()
        self._model_lock = threading.Lock()

    def _get_buffer_lock(self) -> threading.Lock:
        lock = getattr(self, "_buffer_lock", None)
        if lock is None:
            with _CACHE_LOCK:
                lock = getattr(self, "_buffer_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._buffer_lock = lock
        return lock

    def _get_model_lock(self) -> threading.Lock:
        lock = getattr(self, "_model_lock", None)
        if lock is None:
            with _CACHE_LOCK:
                lock = getattr(self, "_model_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._model_lock = lock
        return lock

    def _pcm_to_clean_float(self, chunk_data: object) -> np.ndarray:
        if isinstance(chunk_data, np.ndarray):
            float_data = chunk_data.astype(np.float32, copy=False).reshape(-1)
        else:
            int_data = np.frombuffer(chunk_data, dtype=np.int16)
            float_data = int_data.astype(np.float32) / 32768.0
        if len(float_data) == 0:
            return np.array([], dtype=np.float32)
        if float(np.std(float_data)) > 1e-6:
            chunk_mean = float(np.mean(float_data))
            if not getattr(self, "_dc_initialized", False):
                self._dc_offset = chunk_mean
                self._dc_initialized = True
            else:
                alpha = 0.005 if getattr(self, "_in_speech", False) else 0.05
                self._dc_offset = (1.0 - alpha) * self._dc_offset + alpha * chunk_mean
            return float_data - self._dc_offset
        return float_data

    def flush_utterance(
        self,
        text_queue: Optional[queue.Queue] = None,
        audio_queue: Optional[queue.Queue] = None,
    ) -> str:
        """Non-destructively transcribe currently buffered speech and then reset buffers.

        Used on Push-to-Talk release so speech accumulated in ``audio_buffer``
        (and any remaining queued frames in ``audio_queue``) is transcribed and
        posted to ``text_queue`` before buffers are cleared.
        """
        lock = self._get_buffer_lock()
        drained_chunks: list[np.ndarray] = []
        with lock:
            if audio_queue is not None:
                while True:
                    try:
                        item = audio_queue.get_nowait()
                    except queue.Empty:
                        break
                    chunk_data = item[0] if isinstance(item, tuple) else item
                    clean = self._pcm_to_clean_float(chunk_data)
                    if len(clean) > 0:
                        drained_chunks.append(clean)

            if len(self.audio_buffer) > 0:
                parts = [self.audio_buffer.copy(), *drained_chunks]
            elif len(self._preroll_buffer) > 0:
                parts = [self._preroll_buffer.copy(), *drained_chunks]
            else:
                parts = drained_chunks

            clip = np.concatenate(parts) if parts else np.array([], dtype=np.float32)
            max_samples = int(float(getattr(self, "max_window_seconds", _MAX_UTTERANCE_SECONDS)) * int(getattr(self, "sample_rate", 16000)))
            if max_samples > 0 and len(clip) > max_samples:
                clip = clip[-max_samples:]

            # Snapshot & reset atomically so _transcribe_loop cannot double-transcribe
            self._in_speech = False
            self._onset_frames = 0
            self.audio_buffer = np.array([], dtype=np.float32)
            self._preroll_buffer = np.array([], dtype=np.float32)
            self.silence_duration = 0.0
            self._speech_duration = 0.0
            self.last_transcribe_time = time.time()

        sample_rate = int(getattr(self, "sample_rate", 16000))
        min_speech = float(getattr(self, "min_speech_duration", 0.18))
        min_samples = max(1, int(min_speech * sample_rate))
        if len(clip) < min_samples:
            return ""

        text, latency = self.transcribe(clip, beam_size=5)
        if text and text_queue is not None:
            text_queue.put({
                "text": text,
                "is_partial": False,
                "latency": latency,
                "timestamp": time.time(),
            })
        return text

    def get_audio_diagnostics(self) -> dict[str, object]:
        """Return live audio gate and anti-hallucination telemetry."""
        onset_th = max(self.silence_threshold, self.noise_floor_rms * 3.0)
        return {
            "rms": round(float(self._last_rms), 5),
            "noise_floor": round(float(self.noise_floor_rms), 5),
            "onset_threshold": round(float(onset_th), 5),
            "in_speech": bool(self._in_speech),
            "queue_depth": int(self._last_queue_depth),
            "rejected_hallucinations": int(self._rejected_hallucinations),
        }

    def transcribe(
        self,
        audio_data: np.ndarray,
        beam_size: int = 1,
        initial_prompt: str = None
    ) -> tuple[str, float]:
        """
        Transcribes a 1D float32 numpy audio array
        (normalized to [-1.0, 1.0] at 16kHz).

        Returns a tuple of (transcribed_text, latency_seconds).
        """
        if audio_data is None or len(audio_data) == 0:
            return "", 0.0

        audio_arr = np.asarray(audio_data, dtype=np.float32)
        if audio_arr.size == 0:
            return "", 0.0

        # Remove microphone DC bias without touching constant synthetic test signals.
        if float(np.std(audio_arr)) > 1e-6:
            audio_arr = audio_arr - float(np.mean(audio_arr))

        start_time = time.time()
        prompt = (
            self.initial_prompt
            if initial_prompt is None
            else initial_prompt
        )
        vad_parameters = {
            "threshold": 0.60,
            "min_speech_duration_ms": 200,
            "min_silence_duration_ms": 450,
            "speech_pad_ms": 250,
        }

        model_lock = self._get_model_lock()

        def _run_transcribe() -> str:
            with model_lock:
                segments, _ = self.model.transcribe(
                    audio_arr,
                    language='en',
                    beam_size=beam_size,
                    initial_prompt=prompt,
                    condition_on_previous_text=False,
                    vad_filter=True,
                    vad_parameters=vad_parameters,
                )
                kept: list[str] = []
                for seg in segments:
                    no_speech = getattr(seg, "no_speech_prob", None)
                    avg_logprob = getattr(seg, "avg_logprob", None)
                    comp_ratio = getattr(seg, "compression_ratio", None)
                    if isinstance(no_speech, (int, float)) and no_speech > _NO_SPEECH_MAX_PROB:
                        self._rejected_hallucinations += 1
                        continue
                    if isinstance(avg_logprob, (int, float)) and avg_logprob < _MIN_AVG_LOGPROB:
                        self._rejected_hallucinations += 1
                        continue
                    if isinstance(comp_ratio, (int, float)) and comp_ratio > _MAX_COMPRESSION_RATIO:
                        self._rejected_hallucinations += 1
                        continue
                    seg_text = str(getattr(seg, "text", "") or "").strip()
                    if seg_text:
                        kept.append(seg_text)
            joined = " ".join(kept).strip()
            if joined and is_hallucinated_transcript(joined, prompt):
                self._rejected_hallucinations += 1
                return ""
            return joined

        try:
            text = _run_transcribe()
        except Exception as exc:
            if self.device != "cpu":
                print(
                    f"[WHISPER] Inference failed on {self.device} ({exc}); "
                    f"falling back to cpu/int8."
                )
                with model_lock:
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self.model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type
                    )
                text = _run_transcribe()
            else:
                raise

        latency = time.time() - start_time

        return text, latency

    @staticmethod
    def decode_wav_bytes(wav_bytes: bytes, target_sample_rate: int = 16000) -> np.ndarray:
        """Decode PCM (8/16/24/32-bit) or IEEE float32/64 WAV bytes to mono float32 at target_sample_rate."""
        if not isinstance(wav_bytes, (bytes, bytearray, memoryview)):
            raise ValueError("WAV payload must be bytes")
        raw = bytes(wav_bytes)
        if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            raise ValueError("Invalid WAV header: expected RIFF/WAVE")

        offset = 12
        audio_format: Optional[int] = None
        num_channels: Optional[int] = None
        sample_rate: Optional[int] = None
        bits_per_sample: Optional[int] = None
        data_bytes: Optional[bytes] = None

        while offset + 8 <= len(raw):
            chunk_id = raw[offset:offset + 4]
            chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
            chunk_start = offset + 8
            chunk_end = chunk_start + chunk_size
            if chunk_end > len(raw):
                raise ValueError("Truncated WAV chunk")

            if chunk_id == b"fmt ":
                if chunk_size < 16:
                    raise ValueError("Invalid WAV fmt chunk")
                audio_format, num_channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                    "<HHIIHH", raw, chunk_start
                )
                if audio_format == 0xFFFE and chunk_size >= 40:
                    audio_format = struct.unpack_from("<H", raw, chunk_start + 24)[0]
            elif chunk_id == b"data":
                data_bytes = raw[chunk_start:chunk_end]

            offset = chunk_end + (chunk_size & 1)

        if audio_format is None or num_channels is None or sample_rate is None or bits_per_sample is None:
            raise ValueError("Missing WAV fmt chunk")
        if data_bytes is None:
            raise ValueError("Missing WAV data chunk")
        if num_channels <= 0 or sample_rate <= 0:
            raise ValueError("Invalid WAV channel count or sample rate")
        if len(data_bytes) == 0:
            return np.array([], dtype=np.float32)

        if audio_format == 1:
            # PCM integer
            if bits_per_sample == 8:
                audio = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif bits_per_sample == 16:
                usable = len(data_bytes) - (len(data_bytes) % 2)
                audio = np.frombuffer(data_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
            elif bits_per_sample == 24:
                usable = len(data_bytes) - (len(data_bytes) % 3)
                raw_u8 = np.frombuffer(data_bytes[:usable], dtype=np.uint8).reshape(-1, 3)
                vals = (
                    raw_u8[:, 0].astype(np.int32)
                    | (raw_u8[:, 1].astype(np.int32) << 8)
                    | (raw_u8[:, 2].astype(np.int32) << 16)
                )
                vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
                audio = vals.astype(np.float32) / 8388608.0
            elif bits_per_sample == 32:
                usable = len(data_bytes) - (len(data_bytes) % 4)
                audio = np.frombuffer(data_bytes[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported PCM bit depth: {bits_per_sample}")
        elif audio_format == 3:
            if bits_per_sample == 32:
                usable = len(data_bytes) - (len(data_bytes) % 4)
                audio = np.frombuffer(data_bytes[:usable], dtype="<f4").astype(np.float32, copy=True)
            elif bits_per_sample == 64:
                usable = len(data_bytes) - (len(data_bytes) % 8)
                audio = np.frombuffer(data_bytes[:usable], dtype="<f8").astype(np.float32)
            else:
                raise ValueError(f"Unsupported IEEE float bit depth: {bits_per_sample}")
        else:
            raise ValueError(f"Unsupported WAV format code: {audio_format}")

        if num_channels > 1:
            frame_count = len(audio) // num_channels
            if frame_count == 0:
                return np.array([], dtype=np.float32)
            audio = audio[: frame_count * num_channels].reshape(frame_count, num_channels).mean(axis=1)

        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)

        if sample_rate != target_sample_rate and audio.size > 0:
            target_len = max(1, int(round(len(audio) * (float(target_sample_rate) / float(sample_rate)))))
            src_x = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
            dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            audio = np.interp(dst_x, src_x, audio).astype(np.float32)

        return audio

    def transcribe_audio_array(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        beam_size: int = 5,
        initial_prompt: str | None = None,
    ) -> tuple[str, float]:
        """Thread-safely normalize, resample if needed, and transcribe a numpy audio array."""
        if audio_data is None:
            return "", 0.0
        arr = np.asarray(audio_data, dtype=np.float32)
        if arr.size == 0:
            return "", 0.0
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim > 2:
            arr = arr.reshape(-1)
        target_sr = int(getattr(self, "sample_rate", 16000) or 16000)
        if sample_rate and int(sample_rate) != target_sr and arr.size > 0:
            target_len = max(1, int(round(len(arr) * (float(target_sr) / float(sample_rate)))))
            src_x = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
            dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            arr = np.interp(dst_x, src_x, arr).astype(np.float32)
        return self.transcribe(arr, beam_size=beam_size, initial_prompt=initial_prompt)

    def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        beam_size: int = 5,
        initial_prompt: str | None = None,
    ) -> tuple[str, float]:
        """Decode WAV bytes to 16kHz mono float32 and transcribe thread-safely."""
        target_sr = int(getattr(self, "sample_rate", 16000) or 16000)
        audio = self.decode_wav_bytes(wav_bytes, target_sample_rate=target_sr)
        if audio.size == 0:
            return "", 0.0
        return self.transcribe(audio, beam_size=beam_size, initial_prompt=initial_prompt)

    def transcribe_live(
        self,
        duration: float = 4.0,
        device_index: int = None
    ) -> str:
        """
        Records a short audio chunk (~4 seconds) from sounddevice
        on the specified input device index and returns the transcribed text.
        """
        target_device = (
            self.device_index
            if device_index is None
            else device_index
        )
        num_samples = int(duration * self.sample_rate)

        print(
            f"Recording {duration:.1f}s chunk "
            f"from device index {target_device}..."
        )

        audio_record = sd.rec(
            num_samples,
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32',
            device=target_device
        )
        sd.wait()

        audio_flat = audio_record.flatten()
        text, latency = self.transcribe(audio_flat, beam_size=5)

        print(f"Transcribed ({latency:.2f}s): '{text}'")

        return text

    def start_transcribing(
        self,
        audio_queue: queue.Queue,
        text_queue: queue.Queue
    ):
        """Starts background streaming transcription thread."""
        if self.is_transcribing:
            return

        self.is_transcribing = True
        self.thread = threading.Thread(
            target=self._transcribe_loop,
            args=(audio_queue, text_queue),
            daemon=True
        )
        self.thread.start()

        print(
            "faster-whisper streaming transcriber started "
            "(background thread)."
        )

    def stop_transcribing(self):
        """Stops background streaming transcription thread."""
        self.is_transcribing = False

        if self.thread:
            self.thread.join()

        print("faster-whisper streaming transcriber stopped.")

    def _rms(self, float_audio: np.ndarray) -> float:
        if len(float_audio) == 0:
            return 0.0

        return float(np.sqrt(np.mean(float_audio**2)))

    def _transcribe_loop(
        self,
        audio_queue: queue.Queue,
        text_queue: queue.Queue
    ):
        last_chunk_print = 0.0
        last_diag_print = 0.0
        self._in_speech = False
        self._preroll_buffer = np.array([], dtype=np.float32)
        self.audio_buffer = np.array([], dtype=np.float32)
        self.silence_duration = 0.0
        self._speech_duration = 0.0
        self._dc_offset = 0.0
        self._dc_initialized = False

        while self.is_transcribing:
            try:
                chunk_data, _ = audio_queue.get(timeout=0.1)

                clean_chunk = self._pcm_to_clean_float(chunk_data)
                if len(clean_chunk) == 0:
                    continue

                chunk_rms = self._rms(clean_chunk)
                self._last_rms = chunk_rms
                self._last_queue_depth = audio_queue.qsize()
                # Backpressure guard: if backlog exceeds 32 chunks (~2s), drop oldest stale audio
                while audio_queue.qsize() > 32:
                    try:
                        chunk_data, _ = audio_queue.get_nowait()
                        clean_cand = self._pcm_to_clean_float(chunk_data)
                        if len(clean_cand) > 0:
                            clean_chunk = clean_cand
                            chunk_rms = self._rms(clean_chunk)
                            self._last_rms = chunk_rms
                    except queue.Empty:
                        break

                chunk_duration = len(clean_chunk) / self.sample_rate
                current_time = time.time()
                preroll_samples = int(self.preroll_seconds * self.sample_rate)

                onset_threshold = max(self.silence_threshold, self.noise_floor_rms * 3.0)
                release_threshold = max(self.silence_threshold * 0.67, self.noise_floor_rms * 2.0)

                final_clip = None
                partial_clip = None
                lock = self._get_buffer_lock()
                with lock:
                    if not self._in_speech:
                        if chunk_rms < onset_threshold:
                            self._onset_frames = 0
                            # Slowly adapt ambient room/fan noise floor while IDLE
                            self.noise_floor_rms = float(
                                np.clip(0.95 * self.noise_floor_rms + 0.05 * chunk_rms, 0.002, 0.08)
                            )
                            if preroll_samples > 0:
                                self._preroll_buffer = np.concatenate((self._preroll_buffer, clean_chunk))
                                if len(self._preroll_buffer) > preroll_samples:
                                    self._preroll_buffer = self._preroll_buffer[-preroll_samples:]
                            if current_time - last_diag_print >= 1.0:
                                print(
                                    f"[WHISPER_DIAG] state=IDLE chunk_rms={chunk_rms:.5f} "
                                    f"noise_floor={self.noise_floor_rms:.5f} onset={onset_threshold:.5f} "
                                    f"preroll={len(self._preroll_buffer)/self.sample_rate:.3f}s "
                                    f"audio_queue={audio_queue.qsize()}"
                                )
                                last_diag_print = current_time
                            continue

                        self._onset_frames += 1
                        if preroll_samples > 0:
                            self._preroll_buffer = np.concatenate((self._preroll_buffer, clean_chunk))
                            if len(self._preroll_buffer) > preroll_samples:
                                self._preroll_buffer = self._preroll_buffer[-preroll_samples:]
                        if self._onset_frames < self.min_onset_frames:
                            continue

                        # Speech onset: transition IDLE -> SPEAKING and preserve pre-roll onset audio.
                        self._in_speech = True
                        self._onset_frames = 0
                        self.silence_duration = 0.0
                        self._speech_duration = chunk_duration * self.min_onset_frames
                        if len(self._preroll_buffer) > 0:
                            self.audio_buffer = self._preroll_buffer.copy()
                        else:
                            self.audio_buffer = clean_chunk.copy()
                        self._preroll_buffer = np.array([], dtype=np.float32)
                    else:
                        self.audio_buffer = np.concatenate((self.audio_buffer, clean_chunk))
                        if chunk_rms < release_threshold:
                            self.silence_duration += chunk_duration
                        else:
                            self.silence_duration = 0.0
                            self._speech_duration += chunk_duration

                    # Cap the rolling buffer
                    max_samples = int(self.max_window_seconds * self.sample_rate)
                    if len(self.audio_buffer) > max_samples:
                        self.audio_buffer = self.audio_buffer[-max_samples:]

                    accumulated_duration = len(self.audio_buffer) / self.sample_rate

                    if current_time - last_diag_print >= 1.0:
                        print(
                            f"[WHISPER_DIAG] state=SPEAKING chunk_rms={chunk_rms:.5f} "
                            f"silence={self.silence_duration:.3f}s "
                            f"speech={self._speech_duration:.3f}s "
                            f"buffer={accumulated_duration:.3f}s "
                            f"audio_queue={audio_queue.qsize()}"
                        )
                        last_diag_print = current_time

                    # Immediate endpointing when trailing silence exceeds max_silence (or window cap reached).
                    if (
                        self.silence_duration >= self.max_silence
                        or accumulated_duration >= self.max_window_seconds
                    ):
                        if self._speech_duration >= self.min_speech_duration:
                            final_clip = self.audio_buffer.copy()
                        silence_snapshot = self.silence_duration
                        # Reset to IDLE and seed pre-roll from the trailing chunk
                        self._in_speech = False
                        self.audio_buffer = np.array([], dtype=np.float32)
                        self._preroll_buffer = (
                            clean_chunk[-preroll_samples:].copy()
                            if preroll_samples > 0
                            else np.array([], dtype=np.float32)
                        )
                        self.silence_duration = 0.0
                        self._speech_duration = 0.0
                        self.last_transcribe_time = current_time
                    elif (
                        current_time - self.last_transcribe_time >= self.transcribe_interval
                        and accumulated_duration >= self.min_window_duration
                    ):
                        partial_clip = self.audio_buffer.copy()
                        self.last_transcribe_time = current_time

                if final_clip is not None:
                    text, latency = self.transcribe(final_clip, beam_size=5)
                    print(
                        f"[WHISPER_DIAG] final_check={bool(text)} "
                        f"text_present={bool(text)} "
                        f"silence={silence_snapshot:.3f}s "
                        f"required={self.max_silence:.3f}s"
                    )
                    if text:
                        text_queue.put({
                            "text": text,
                            "is_partial": False,
                            "latency": latency,
                            "timestamp": current_time,
                        })
                    continue

                if partial_clip is not None:
                    if current_time - last_chunk_print >= 1.0:
                        print(
                            f"[WHISPER] transcribing partial "
                            f"{accumulated_duration*1000:.1f} ms"
                        )
                        last_chunk_print = current_time

                    text, latency = self.transcribe(partial_clip, beam_size=1)
                    if text:
                        text_queue.put({
                            "text": text,
                            "is_partial": True,
                            "latency": latency,
                            "timestamp": current_time,
                        })

            except queue.Empty:
                continue

            except Exception as e:
                import traceback
                print(
                    f"[WHISPER] exception in loop:\n"
                    f"{traceback.format_exc()}"
                )


def transcribe_live(
    duration: float = 4.0,
    device_index: int = DEFAULT_MIC_DEVICE_INDEX,
    model_size: str = DEFAULT_WHISPER_MODEL
) -> str:
    """Standalone helper function to capture audio and transcribe it."""
    transcriber = WhisperTranscriber(
        model_size=model_size,
        device_index=device_index
    )

    return transcriber.transcribe_live(
        duration=duration,
        device_index=device_index
    )
