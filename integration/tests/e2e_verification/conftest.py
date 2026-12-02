"""
Shared fixtures, local TTS audio generators, network/paid-API tripwires,
and isolated runtime helpers for the Magic Mirror E2E verification suite.

Strictly R4-compliant: 100% free, open, and local tools only.
"""
from __future__ import annotations

import http.client
import io
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Self-contained sys.path setup (works without manual PYTHONPATH)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
VIS_ROOT = REPO_ROOT / "MagicMirror_Visualisation"
NLP_ROOT = REPO_ROOT / "magic_mirror_nlp" / "nlp"
NLP_SANDBOX = NLP_ROOT / "sandbox"

for _p in (str(REPO_ROOT), str(VIS_ROOT), str(NLP_ROOT), str(NLP_SANDBOX)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ASSETS_DIR = REPO_ROOT / "assets"
MODELS_DIR = ASSETS_DIR / "models"
CATALOGUE_DB = ASSETS_DIR / "catalogue.db"
NLP_SCHEMA_PATH = NLP_ROOT / "nlp_schema.json"

REQUIRED_COMMANDS = (
    "display animal",
    "display oxygen",
    "display DNA on my hand",
    "make it rotate",
    "remove animal",
)


# ---------------------------------------------------------------------------
# Local Free Windows TTS (System.Speech.Synthesis.SpeechSynthesizer)
# ---------------------------------------------------------------------------
def synthesize_speech_wav(phrase: str, out_path: Path, sample_rate: int = 16000) -> Path:
    """Synthesize a 16 kHz mono 16-bit PCM WAV locally using Windows SpeechSynthesizer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    escaped_phrase = phrase.replace("'", "''")
    escaped_path = str(out_path).replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.Rate = 0; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        f"{int(sample_rate)}, "
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$synth.SetOutputToWaveFile('{escaped_path}', $fmt); "
        f"$synth.Speak('{escaped_phrase}'); "
        "$synth.SetOutputToNull(); "
        "$synth.Dispose()"
    )
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size <= 44:
        raise RuntimeError(
            f"Local SpeechSynthesizer failed for {phrase!r}: rc={proc.returncode} stderr={proc.stderr!r}"
        )
    return out_path


def load_wav_int16(wav_path: Path) -> Tuple[np.ndarray, int]:
    """Load a mono 16-bit PCM WAV file into an int16 numpy array and sample rate."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if channels != 1 or sampwidth != 2:
        raise ValueError(f"Expected mono 16-bit PCM WAV, got ch={channels} width={sampwidth}")
    pcm = np.frombuffer(frames, dtype=np.int16).copy()
    return pcm, sample_rate


def pad_pcm_silence(
    pcm_int16: np.ndarray,
    leading_sec: float = 0.55,
    trailing_sec: float = 0.75,
    sample_rate: int = 16000,
    amplitude_scale: float = 1.0,
    dc_offset: int = 0,
) -> np.ndarray:
    """Pad int16 PCM waveform with leading/trailing silence and optional scaling/DC offset."""
    scaled = np.clip(
        pcm_int16.astype(np.float32) * float(amplitude_scale) + float(dc_offset),
        -32768.0,
        32767.0,
    ).astype(np.int16)
    lead = np.full(max(0, int(round(leading_sec * sample_rate))), int(dc_offset), dtype=np.int16)
    trail = np.full(max(0, int(round(trailing_sec * sample_rate))), int(dc_offset), dtype=np.int16)
    return np.concatenate([lead, scaled, trail])


def pcm_int16_to_float32(pcm_int16: np.ndarray) -> np.ndarray:
    return pcm_int16.astype(np.float32) / 32768.0


def normalize_asr_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return " ".join(cleaned.split())


def is_final_asr_event(event: Dict[str, Any]) -> bool:
    if "is_final" in event and event["is_final"] is True:
        return True
    if "is_partial" in event and event["is_partial"] is False:
        return True
    return False


def stream_pcm_and_collect(
    transcriber: Any,
    pcm_int16: np.ndarray,
    *,
    chunk_samples: int = 1024,
    chunk_interval_sec: float = 0.064,
    timeout: float = 14.0,
) -> List[Dict[str, Any]]:
    """
    Feed int16 PCM chunks into WhisperTranscriber.start_transcribing(audio_queue, text_queue)
    at realistic microphone cadence and collect emitted transcript events.
    """
    audio_q: queue.Queue = queue.Queue()
    text_q: queue.Queue = queue.Queue()
    events: List[Dict[str, Any]] = []
    feed_done = threading.Event()

    def _feeder() -> None:
        idx = 0
        ts = 100.0
        n = len(pcm_int16)
        while idx < n and not feed_done.is_set():
            chunk = pcm_int16[idx : idx + chunk_samples]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode="constant")
            audio_q.put((chunk.tobytes(), ts))
            idx += chunk_samples
            ts += chunk_samples / 16000.0
            time.sleep(chunk_interval_sec)
        feed_done.set()

    transcriber.start_transcribing(audio_q, text_q)
    feeder_thread = threading.Thread(target=_feeder, daemon=True)
    feeder_thread.start()

    deadline = time.monotonic() + timeout
    saw_final = False
    try:
        while time.monotonic() < deadline:
            try:
                ev = text_q.get(timeout=0.1)
                events.append(ev)
                if is_final_asr_event(ev) and (ev.get("text") or "").strip():
                    saw_final = True
                    break
            except queue.Empty:
                if saw_final:
                    break
                if feed_done.is_set() and audio_q.empty():
                    # Wait briefly after feed finishes for final flush
                    grace_end = min(deadline, time.monotonic() + 2.5)
                    while time.monotonic() < grace_end:
                        try:
                            ev = text_q.get(timeout=0.1)
                            events.append(ev)
                            if is_final_asr_event(ev) and (ev.get("text") or "").strip():
                                saw_final = True
                                break
                        except queue.Empty:
                            continue
                    break
    finally:
        feed_done.set()
        feeder_thread.join(timeout=2.0)
        transcriber.stop_transcribing()
        while not text_q.empty():
            try:
                events.append(text_q.get_nowait())
            except queue.Empty:
                break
    return events


@pytest.fixture(scope="session")
def speech_wav_cache(tmp_path_factory) -> Callable[[str], Path]:
    """Session-cached local 16 kHz mono 16-bit PCM WAV generator."""
    cache_dir = tmp_path_factory.mktemp("e2e_tts_wavs")
    cache: Dict[str, Path] = {}

    def _get_wav(phrase: str) -> Path:
        key = phrase.strip()
        if key not in cache:
            slug = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_") or "phrase"
            out_path = cache_dir / f"{slug}_{len(cache)}.wav"
            synthesize_speech_wav(key, out_path)
            cache[key] = out_path
        return cache[key]

    return _get_wav


@pytest.fixture(scope="session")
def shared_whisper_model():
    """
    Session-scoped WhisperTranscriber loaded locally (offline cache) for fast
    stateless `transcribe(..., beam_size=5)` checks.
    """
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from asr.whisper_transcriber import WhisperTranscriber
        return WhisperTranscriber()
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline


@pytest.fixture
def make_streaming_transcriber(monkeypatch):
    """Factory yielding fresh WhisperTranscriber instances for streaming tests."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    created = []

    def _factory(**kwargs):
        from asr.whisper_transcriber import WhisperTranscriber
        wt = WhisperTranscriber(**kwargs)
        created.append(wt)
        return wt

    yield _factory

    for wt in created:
        try:
            if getattr(wt, "is_transcribing", False):
                wt.stop_transcribing()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Ollama Probe & NLP / Fusion Helpers
# ---------------------------------------------------------------------------
def is_ollama_available(model_name: str = "qwen2.5:3b", timeout: float = 1.5) -> bool:
    from sandbox.config import OLLAMA_HOST
    url = OLLAMA_HOST.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        return any(m == model_name or m.startswith(model_name.split(":")[0]) for m in models)
    except Exception:
        return False


def validate_nlp_state_schema(state: Dict[str, Any]) -> None:
    """Assert required top-level and nested fields from nlp_schema.json."""
    with NLP_SCHEMA_PATH.open("r", encoding="utf-8") as f:
        schema = json.load(f)
    for req_key in schema["required"]:
        assert req_key in state, f"Missing required NLP schema key: {req_key!r}"

    allowed_intents = set(
        schema["properties"]["speaker_activity"]["items"]["properties"]["intent"]["enum"]
    )
    assert isinstance(state["speaker_activity"], list)
    for act in state["speaker_activity"]:
        assert act["intent"] in allowed_intents, f"Invalid intent: {act['intent']!r}"
        assert isinstance(act["confidence"], (int, float))

    sg = state["semantic_graph"]
    assert isinstance(sg.get("entities"), list)
    assert isinstance(sg.get("relationships"), list)
    for ent in sg["entities"]:
        for k in ("id", "name", "class", "status"):
            assert k in ent, f"Entity missing {k!r}: {ent}"


def make_nlp_json(
    text: str,
    intent: str = "demonstrating",
    entities: Optional[List[Dict[str, Any]]] = None,
    corefs: Optional[List[Dict[str, str]]] = None,
    rels: Optional[List[Dict[str, Any]]] = None,
    confidence: float = 0.95,
    timestamp: Optional[float] = None,
) -> str:
    payload = {
        "timestamp": timestamp if timestamp is not None else time.time(),
        "is_partial": False,
        "text_segment": text,
        "speaker_activity": [{"intent": intent, "confidence": confidence}],
        "semantic_graph": {
            "entities": entities or [],
            "relationships": rels or [],
            "quantities": [],
        },
        "explicit_information": [],
        "inferred_information": [],
        "coreference_resolutions": corefs or [],
        "explanation_state": {
            "current_topic": "test",
            "active_concept": "test",
            "recent_entities": [],
        },
    }
    return json.dumps(payload)


def make_scene_state(
    hand_available: bool = False,
    table_available: bool = False,
    bbox: Tuple[float, float, float, float] = (0.30, 0.20, 0.70, 0.80),
    concept_label: Optional[str] = None,
    frame_id: int = 1,
) -> Any:
    """Create a lightweight duck-typed SceneState compatible with MultimodalRuntime and _draw_visual_opportunity."""
    @dataclass
    class _Gesture:
        value: str = "none"

    @dataclass
    class _Activity:
        left_hand_gesture: _Gesture = field(default_factory=_Gesture)
        right_hand_gesture: _Gesture = field(default_factory=_Gesture)
        motion: str = "none"

    @dataclass
    class _OppType:
        value: str

    @dataclass
    class _Opportunity:
        available: bool
        type: _OppType
        bbox: Tuple[float, float, float, float]
        center: Tuple[float, float]
        concept_label: Optional[str] = None

    @dataclass
    class _Scene:
        timestamp: float
        frame_id: int
        activity: _Activity
        relationships: list
        visual_opportunity: Optional[_Opportunity]

    opp = None
    if hand_available or table_available or concept_label is not None:
        opp_type = "on_hand" if hand_available else ("pointing_target" if table_available else "in_front_of_person")
        cx = (bbox[0] + bbox[2]) * 0.5
        cy = (bbox[1] + bbox[3]) * 0.5
        opp = _Opportunity(
            available=True,
            type=_OppType(value=opp_type),
            bbox=bbox,
            center=(cx, cy),
            concept_label=concept_label,
        )

    return _Scene(
        timestamp=time.time(),
        frame_id=frame_id,
        activity=_Activity(),
        relationships=[],
        visual_opportunity=opp,
    )


# ---------------------------------------------------------------------------
# Isolation & R4 Tripwire Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def isolated_nlp_outputs(tmp_path, monkeypatch):
    """Redirect RUNTIME_OUTPUTS_DIR / SANDBOX_OUTPUTS_DIR so repo nlp_state_latest.json is never modified."""
    rt_dir = tmp_path / "runtime_outputs"
    sb_dir = tmp_path / "sandbox_runtime_outputs"
    rt_dir.mkdir(parents=True, exist_ok=True)
    sb_dir.mkdir(parents=True, exist_ok=True)

    import sandbox.config as sb_cfg
    import sandbox.extraction.qwen_extractor as qwen_mod

    monkeypatch.setattr(sb_cfg, "RUNTIME_OUTPUTS_DIR", str(rt_dir), raising=False)
    monkeypatch.setattr(sb_cfg, "SANDBOX_OUTPUTS_DIR", str(sb_dir), raising=False)
    monkeypatch.setattr(qwen_mod, "RUNTIME_OUTPUTS_DIR", str(rt_dir), raising=False)
    monkeypatch.setattr(qwen_mod, "SANDBOX_OUTPUTS_DIR", str(sb_dir), raising=False)
    return rt_dir, sb_dir


@pytest.fixture
def isolated_generation_engine(tmp_path):
    """Isolated ConceptAssetStore + GenerationEngine backed by local CC0 assets and catalogue.db."""
    from MagicMirror_Visualisation.src.perception.assets import ConceptAssetStore
    from integration.generation import GenerationEngine

    store = ConceptAssetStore(asset_dir=tmp_path / "store_assets")
    engine = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path / "gen_assets",
        asset_pack_dir=MODELS_DIR,
        catalogue_db=CATALOGUE_DB,
    )
    try:
        yield engine, store
    finally:
        engine.shutdown(wait=False)


def _is_loopback_host(host: Any) -> bool:
    if host is None:
        return False
    h = str(host).strip().lower()
    if h in ("localhost", "127.0.0.1", "::1", "[::1]"):
        return True
    if h.startswith("127."):
        return True
    return False


@pytest.fixture
def r4_network_and_paid_api_guard(monkeypatch):
    """
    Enforces R4 (Free & Local Only):
    - Scrubs GEMINI_API_KEY, BFL_API_KEY, BLACK_FOREST_LABS_API_KEY
    - Blocks google.genai in sys.modules
    - Blocks non-loopback socket/HTTP connections (allows localhost/127.0.0.1 only)
    - Spies on FluxCloudProvider.generate/edit to fail immediately if invoked
    - Forces HF_HUB_OFFLINE=1 so local Whisper cache does not probe huggingface.co
    """
    for key in ("GEMINI_API_KEY", "BFL_API_KEY", "BLACK_FOREST_LABS_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setitem(sys.modules, "google.genai", None)

    violations: List[str] = []
    flux_calls: List[str] = []

    orig_create_conn = socket.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_https_connect = http.client.HTTPSConnection.connect
    orig_http_connect = http.client.HTTPConnection.connect

    def _guarded_create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, (tuple, list)) and address else address
        if not _is_loopback_host(host):
            msg = f"R4 violation: external socket.create_connection to {address!r}"
            violations.append(msg)
            raise AssertionError(msg)
        return orig_create_conn(address, *args, **kwargs)

    def _guarded_urlopen(url, *args, **kwargs):
        url_str = url.full_url if hasattr(url, "full_url") else str(url)
        from urllib.parse import urlparse
        parsed = urlparse(url_str)
        if parsed.scheme in ("http", "https") and not _is_loopback_host(parsed.hostname):
            msg = f"R4 violation: external urllib.request.urlopen to {url_str!r}"
            violations.append(msg)
            raise AssertionError(msg)
        return orig_urlopen(url, *args, **kwargs)

    def _guarded_https_connect(self):
        if not _is_loopback_host(getattr(self, "host", None)):
            msg = f"R4 violation: external HTTPSConnection to {self.host!r}"
            violations.append(msg)
            raise AssertionError(msg)
        return orig_https_connect(self)

    def _guarded_http_connect(self):
        if not _is_loopback_host(getattr(self, "host", None)):
            msg = f"R4 violation: external HTTPConnection to {self.host!r}"
            violations.append(msg)
            raise AssertionError(msg)
        return orig_http_connect(self)

    monkeypatch.setattr(socket, "create_connection", _guarded_create_connection)
    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", _guarded_https_connect)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", _guarded_http_connect)

    from integration.generation.providers.flux_cloud import FluxCloudProvider

    def _forbidden_flux_generate(self, request):
        flux_calls.append(f"generate:{getattr(request, 'concept', '')}")
        raise AssertionError("R4 violation: FluxCloudProvider.generate must never be called")

    def _forbidden_flux_edit(self, request):
        flux_calls.append(f"edit:{getattr(request, 'concept', '')}")
        raise AssertionError("R4 violation: FluxCloudProvider.edit must never be called")

    monkeypatch.setattr(FluxCloudProvider, "generate", _forbidden_flux_generate)
    monkeypatch.setattr(FluxCloudProvider, "edit", _forbidden_flux_edit)

    return {"violations": violations, "flux_calls": flux_calls}


@pytest.fixture
def cv2_window_cleanup():
    """Guarantees OpenCV windows are destroyed after any HighGUI test."""
    try:
        yield
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


@pytest.fixture
def isolated_live_demo_env(tmp_path, monkeypatch, cv2_window_cleanup):
    """
    Isolates integration_live_demo module globals (_GEN_ENGINE, _ASSET_STORE,
    _LatencyTrace path, _draw_visual_opportunity metadata) so run() never writes
    to repo latency_trace.jsonl or shuts down shared production singletons.
    """
    import integration_live_demo as demo
    from MagicMirror_Visualisation.src.perception.assets import ConceptAssetStore
    from integration.generation import GenerationEngine

    trace_path = tmp_path / "latency_trace_test.jsonl"
    orig_trace_cls = demo._LatencyTrace
    orig_asset_store = demo._ASSET_STORE
    orig_gen_engine = demo._GEN_ENGINE
    orig_trace_attr = getattr(demo._draw_visual_opportunity, "_trace", None)
    orig_fid_attr = getattr(demo._draw_visual_opportunity, "_frame_id", None)
    orig_vid_attr = getattr(demo._draw_visual_opportunity, "_active_visual_id", None)

    class _IsolatedLatencyTrace(orig_trace_cls):
        def __init__(self, _ignored_path: Path) -> None:
            super().__init__(trace_path)

    fresh_store = ConceptAssetStore(asset_dir=tmp_path / "live_assets")
    fresh_engine = GenerationEngine(
        asset_store=fresh_store,
        asset_dir=tmp_path / "live_gen_assets",
        asset_pack_dir=MODELS_DIR,
        catalogue_db=CATALOGUE_DB,
    )

    monkeypatch.setattr(demo, "_LatencyTrace", _IsolatedLatencyTrace)
    monkeypatch.setattr(demo, "_ASSET_STORE", fresh_store)
    monkeypatch.setattr(demo, "_GEN_ENGINE", fresh_engine)

    try:
        yield {
            "demo": demo,
            "trace_path": trace_path,
            "asset_store": fresh_store,
            "gen_engine": fresh_engine,
        }
    finally:
        try:
            fresh_engine.shutdown(wait=False)
        except Exception:
            pass
        demo._ASSET_STORE = orig_asset_store
        demo._GEN_ENGINE = orig_gen_engine
        demo._draw_visual_opportunity._trace = orig_trace_attr
        demo._draw_visual_opportunity._frame_id = orig_fid_attr
        demo._draw_visual_opportunity._active_visual_id = orig_vid_attr


class SyntheticCamera:
    """Stub implementing Camera interface for opaque-box integration_live_demo.run() tests."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        none_every: int = 0,
        none_burst_start: int = 0,
        frame_delay_sec: float = 0.01,
    ) -> None:
        self.width = width
        self.height = height
        self.none_every = none_every
        self.none_burst_start = none_burst_start
        self.frame_delay_sec = frame_delay_sec
        self._opened = False
        self._count = 0

    def is_opened(self) -> bool:
        return self._opened

    def open(self) -> None:
        self._opened = True

    def read(self):
        from src.camera.capture import CapturedFrame

        if not self._opened:
            return None
        time.sleep(self.frame_delay_sec)
        self._count += 1
        if self.none_burst_start > 0 and self._count <= self.none_burst_start:
            return None
        if self.none_every > 0 and (self._count % self.none_every == 0):
            return None
        img = np.full((self.height, self.width, 3), 90, dtype=np.uint8)
        return CapturedFrame(
            frame_id=self._count,
            capture_timestamp=time.time(),
            image=img,
        )

    def release(self) -> None:
        self._opened = False


class StubSceneBuilder:
    """Stub implementing SceneBuilder interface with optional simulated perception latency."""

    def __init__(self, process_delay_sec: float = 0.0, hand_available: bool = True) -> None:
        self.process_delay_sec = process_delay_sec
        self.hand_available = hand_available
        self.process_calls = 0

    def open(self) -> None:
        return None

    def process(self, frame_data):
        if self.process_delay_sec > 0.0:
            time.sleep(self.process_delay_sec)
        self.process_calls += 1
        scene = make_scene_state(
            hand_available=self.hand_available,
            frame_id=getattr(frame_data, "frame_id", self.process_calls),
        )
        return (scene, None)

    def close(self) -> None:
        return None
