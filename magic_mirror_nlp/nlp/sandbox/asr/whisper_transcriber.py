
import time
import threading
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import queue
from sandbox.config import (
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_MIC_DEVICE_INDEX,
    DEFAULT_WHISPER_PROMPT
)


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
        self.max_window_seconds = 30
        self.transcribe_interval = 0.5
        self.last_transcribe_time = 0.0

        # Silence & speech onset detection
        self.silence_threshold = 0.01
        self.silence_duration = 0.0
        self.max_silence = 0.45  # seconds of silence before committing buffer
        self.preroll_seconds = 0.35
        self.min_window_duration = 0.5
        self.min_speech_duration = 0.12
        self._preroll_buffer = np.array([], dtype=np.float32)
        self._in_speech = False
        self._speech_duration = 0.0
        self._dc_offset = 0.0
        self._dc_initialized = False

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
            "threshold": 0.45,
            "min_speech_duration_ms": 120,
            "min_silence_duration_ms": 450,
            "speech_pad_ms": 250,
        }

        def _run_transcribe() -> str:
            segments, _ = self.model.transcribe(
                audio_arr,
                language='en',
                beam_size=beam_size,
                initial_prompt=prompt,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters=vad_parameters,
            )
            return " ".join(seg.text for seg in segments).strip()

        try:
            text = _run_transcribe()
        except Exception as exc:
            if self.device != "cpu":
                print(
                    f"[WHISPER] Inference failed on {self.device} ({exc}); "
                    f"falling back to cpu/int8."
                )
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

                # Convert 16-bit PCM bytes to float32 array
                int_data = np.frombuffer(chunk_data, dtype=np.int16)
                float_data = int_data.astype(np.float32) / 32768.0
                if len(float_data) == 0:
                    continue

                # Track & subtract slow microphone DC bias while leaving constant synthetic signals intact.
                if float(np.std(float_data)) > 1e-6:
                    chunk_mean = float(np.mean(float_data))
                    if not self._dc_initialized:
                        self._dc_offset = chunk_mean
                        self._dc_initialized = True
                    else:
                        alpha = 0.005 if self._in_speech else 0.05
                        self._dc_offset = (1.0 - alpha) * self._dc_offset + alpha * chunk_mean
                    clean_chunk = float_data - self._dc_offset
                else:
                    clean_chunk = float_data

                chunk_rms = self._rms(clean_chunk)
                chunk_duration = len(clean_chunk) / self.sample_rate
                current_time = time.time()
                preroll_samples = int(self.preroll_seconds * self.sample_rate)

                if not self._in_speech:
                    if chunk_rms < self.silence_threshold:
                        if preroll_samples > 0:
                            self._preroll_buffer = np.concatenate((self._preroll_buffer, clean_chunk))
                            if len(self._preroll_buffer) > preroll_samples:
                                self._preroll_buffer = self._preroll_buffer[-preroll_samples:]
                        if current_time - last_diag_print >= 1.0:
                            print(
                                f"[WHISPER_DIAG] state=IDLE chunk_rms={chunk_rms:.5f} "
                                f"preroll={len(self._preroll_buffer)/self.sample_rate:.3f}s "
                                f"audio_queue={audio_queue.qsize()}"
                            )
                            last_diag_print = current_time
                        continue

                    # Speech onset: transition IDLE -> SPEAKING and preserve pre-roll onset audio.
                    self._in_speech = True
                    self.silence_duration = 0.0
                    self._speech_duration = chunk_duration
                    if len(self._preroll_buffer) > 0:
                        self.audio_buffer = np.concatenate((self._preroll_buffer, clean_chunk))
                    else:
                        self.audio_buffer = clean_chunk.copy()
                    self._preroll_buffer = np.array([], dtype=np.float32)
                else:
                    self.audio_buffer = np.concatenate((self.audio_buffer, clean_chunk))
                    if chunk_rms < self.silence_threshold:
                        self.silence_duration += chunk_duration
                    else:
                        self.silence_duration = 0.0
                        self._speech_duration += chunk_duration

                # Cap the rolling buffer
                max_samples = self.max_window_seconds * self.sample_rate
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
                        text, latency = self.transcribe(self.audio_buffer, beam_size=5)
                        print(
                            f"[WHISPER_DIAG] final_check={bool(text)} "
                            f"text_present={bool(text)} "
                            f"silence={self.silence_duration:.3f}s "
                            f"required={self.max_silence:.3f}s"
                        )
                        if text:
                            text_queue.put({
                                "text": text,
                                "is_partial": False,
                                "latency": latency,
                                "timestamp": current_time,
                            })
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
                    continue

                # Emit fast beam=1 partial updates during active speech
                if (
                    current_time - self.last_transcribe_time >= self.transcribe_interval
                    and accumulated_duration >= self.min_window_duration
                ):
                    if current_time - last_chunk_print >= 1.0:
                        print(
                            f"[WHISPER] transcribing partial "
                            f"{accumulated_duration*1000:.1f} ms"
                        )
                        last_chunk_print = current_time

                    text, latency = self.transcribe(self.audio_buffer, beam_size=1)
                    if text:
                        text_queue.put({
                            "text": text,
                            "is_partial": True,
                            "latency": latency,
                            "timestamp": current_time,
                        })
                    self.last_transcribe_time = current_time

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
