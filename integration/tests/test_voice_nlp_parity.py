"""Voice, Whisper, FastProcessor, Qwen routing, and concept resolution parity tests (M2)."""
from __future__ import annotations

import io
import json
import queue
import struct
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(ROOT),
    str(ROOT / "MagicMirror_Visualisation"),
    str(ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"),
    str(ROOT / "magic_mirror_nlp" / "nlp"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr.whisper_transcriber import WhisperTranscriber, is_hallucinated_transcript
from config import DEFAULT_WHISPER_PROMPT
from extraction.fast_processor import FastProcessor, parse_simple_command
from extraction.qwen_extractor import QwenExtractor
from integration.adapters.asset_store import ConceptAssetStore
from integration.adapters.nlp_adapter import NlpAdapter
from integration.generation import GenerationEngine
from integration.generation.asset_retrieval import Local3DAssetRetriever
from integration.generation.instant_engine import (
    InstantRepresentationEngine,
    RepresentationUnavailableError,
)
from integration.generation.representation_planner import validate_concept
from integration.generation.schemas import GenerationRequest, JobState
from integration.multimodal_fusion.schemas import ActionType, AnchorType
from integration.web.server import MirrorHttpServer
from integration.web.session import LiveMirrorSession
from utils.validator import NLPValidator


def _make_pcm16_wav(samples: np.ndarray, sample_rate: int = 16000, channels: int = 1) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    if channels > 1 and pcm.ndim == 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_float32_wav(samples: np.ndarray, sample_rate: int = 16000, channels: int = 1) -> bytes:
    arr = np.asarray(samples, dtype="<f4")
    if channels > 1 and arr.ndim == 1:
        arr = np.repeat(arr[:, None], channels, axis=1).reshape(-1)
    data_bytes = arr.tobytes()
    fmt_chunk = struct.pack("<HHIIHH", 3, channels, sample_rate, sample_rate * channels * 4, channels * 4, 32)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data_bytes))
    return (
        b"RIFF"
        + struct.pack("<I", riff_size)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt_chunk))
        + fmt_chunk
        + b"data"
        + struct.pack("<I", len(data_bytes))
        + data_bytes
    )


def _make_mock_transcriber(transcript_text: str = "Imagine a dog on my hand") -> WhisperTranscriber:
    obj = WhisperTranscriber.__new__(WhisperTranscriber)
    obj.model_size = "base.en"
    obj.device = "cpu"
    obj.compute_type = "int8"
    obj.sample_rate = 16000
    obj.device_index = 1
    obj.initial_prompt = DEFAULT_WHISPER_PROMPT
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
    obj._buffer_lock = threading.Lock()
    obj._model_lock = threading.Lock()

    class _FakeModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.active_threads = 0
            self.max_concurrent = 0

        def transcribe(self, audio, **kwargs):
            self.active_threads += 1
            self.max_concurrent = max(self.max_concurrent, self.active_threads)
            try:
                time.sleep(0.01)
                self.calls.append({"len": len(audio), **kwargs})
                seg = SimpleNamespace(
                    text=transcript_text,
                    no_speech_prob=0.05,
                    avg_logprob=-0.20,
                    compression_ratio=1.1,
                )
                return [seg], {}
            finally:
                self.active_threads -= 1

    obj.model = _FakeModel()
    return obj


# ---------------------------------------------------------------------------
# 1. FastProcessor Parity: imagine, summon/generate/place, Move it there / Put it here
# ---------------------------------------------------------------------------


def test_fast_processor_imagine_and_summon_verbs_parity():
    validator = NLPValidator()
    imagine_res = parse_simple_command("Imagine a dog on my hand")
    show_res = parse_simple_command("Show me a dog on my hand")
    assert imagine_res is not None
    assert show_res is not None

    valid, err = validator.validate_output(imagine_res)
    assert valid, err

    assert imagine_res["speaker_activity"][0]["intent"] == show_res["speaker_activity"][0]["intent"] == "demonstrating"
    assert imagine_res["semantic_graph"]["entities"][0]["name"] == "dog"
    assert imagine_res["semantic_graph"]["relationships"] == show_res["semantic_graph"]["relationships"]

    for phrase, expected_concept, expected_anchor in (
        ("summon a cat", "cat", None),
        ("generate a solar system", "solar system", None),
        ("place a puppy on the desk", "puppy", "desk"),
        ("put a coffee mug on my hand", "coffee mug", "hand"),
        ("show me a black hole", "black hole", None),
    ):
        res = parse_simple_command(phrase)
        assert res is not None, f"Expected fast-path match for {phrase!r}"
        assert res["semantic_graph"]["entities"][0]["name"] == expected_concept
        if expected_anchor:
            assert any(
                r["predicate"] == "anchored_on" and r["object"] == expected_anchor
                for r in res["semantic_graph"]["relationships"]
            )


def test_fast_processor_followup_move_there_and_put_here():
    fp = FastProcessor()
    validator = NLPValidator()

    create_res = fp.parse_command("Imagine a dog on my hand")
    assert create_res is not None
    assert fp.active_concept == "dog"

    move_there = fp.parse_command("Move it there")
    assert move_there is not None
    valid, err = validator.validate_output(move_there)
    assert valid, err
    assert move_there["speaker_activity"][0]["intent"] == "instructing"
    assert move_there["coreference_resolutions"] == [{"text_reference": "it", "resolved_entity": "dog"}]
    assert move_there["semantic_graph"]["relationships"] == [
        {"subject": "dog", "predicate": "anchored_on", "object": "pointer", "type": "spatial", "confidence": 1.0}
    ]

    put_here = fp.parse_command("Put it here")
    assert put_here is not None
    valid2, err2 = validator.validate_output(put_here)
    assert valid2, err2
    assert put_here["semantic_graph"]["relationships"][0]["object"] == "pointer"

    # Existing follow-up commands continue working
    spin_res = fp.parse_command("Make it spin")
    assert spin_res is not None
    assert spin_res["semantic_graph"]["relationships"][0]["object"] == "spinning"
    remove_res = fp.parse_command("Remove it")
    assert remove_res is not None
    assert fp.active_concept is None
    assert fp.parse_command("Move it there") is None


# ---------------------------------------------------------------------------
# 2. LiveMirrorSession.submit_command Qwen / Fallback Routing & NlpAdapter
# ---------------------------------------------------------------------------


def test_submit_command_routes_natural_commands_via_qwen_and_offline_fallback(tmp_path):
    store = ConceptAssetStore(asset_dir=tmp_path)
    cat_db = ROOT / "assets" / "catalogue.db"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path,
        asset_pack_dir=ROOT / "assets" / "models",
        catalogue_db=cat_db if cat_db.is_file() else None,
    )

    qwen = QwenExtractor()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        qwen_extractor=qwen,
    )
    session.start()
    try:
        # 1. Mocked QwenExtractor handles natural command when idle
        fake_qwen_resp = {
            "message": {
                "content": json.dumps({
                    "speaker_activity": [{"intent": "explaining", "confidence": 0.95}],
                    "semantic_graph": {
                        "entities": [{"id": "photosynthesis", "name": "photosynthesis", "class": "process", "status": "new_explicit"}],
                        "relationships": [],
                        "quantities": [],
                    },
                    "explicit_information": ["photosynthesis"],
                    "inferred_information": [],
                    "coreference_resolutions": [],
                    "explanation_state": {"current_topic": "photosynthesis", "active_concept": "photosynthesis", "recent_entities": ["photosynthesis"]},
                })
            }
        }
        with patch("extraction.qwen_extractor.ollama.chat", return_value=fake_qwen_resp):
            snap = session.submit_command("explain photosynthesis")
        assert snap["plan"] is not None
        assert snap["plan"]["action"] == "CREATE"
        assert snap["active_concept"] == "photosynthesis"
        assert snap["nlp"]["parser"] == "semantic"

        # Clear and verify offline Ollama fallback does NOT silently drop natural commands as ActionType.NONE
        session.clear_visual()
        with patch("extraction.qwen_extractor.ollama.chat", side_effect=ConnectionError("offline")):
            snap_ferrari = session.submit_command("can you create a red Ferrari")
            assert snap_ferrari["plan"]["action"] == "CREATE"
            assert snap_ferrari["active_concept"] == "ferrari"

            session.clear_visual()
            snap_photo = session.submit_command("explain photosynthesis")
            assert snap_photo["plan"]["action"] == "CREATE"
            assert snap_photo["active_concept"] == "photosynthesis"

            session.clear_visual()
            snap_question = session.submit_command("what does a water molecule look like?")
            assert snap_question["plan"]["action"] == "CREATE"
            assert "water molecule" in (snap_question["active_concept"] or "").lower()

            session.clear_visual()
            snap_put = session.submit_command("put a puppy on the desk")
            assert snap_put["plan"]["action"] == "CREATE"
            assert snap_put["active_concept"] == "puppy"
            assert snap_put["vision"]["anchor_mode"] == "desk"

        # Orphan follow-up when idle MUST still emit ActionType.NONE
        session.clear_visual()
        snap_idle = session.submit_command("Make it spin")
        assert snap_idle["plan"]["action"] == "NONE"
        assert snap_idle["active_concept"] is None
    finally:
        session.stop()


def test_nlp_adapter_handles_nullable_qwen_fields():
    raw = json.dumps({
        "timestamp": 100.0,
        "is_partial": False,
        "text_segment": "show me a puppy",
        "speaker_activity": [{"intent": "demonstrating", "confidence": None}],
        "semantic_graph": {
            "entities": [{"id": "puppy", "name": "puppy", "class": None, "status": None}],
            "relationships": [{"subject": "puppy", "predicate": "anchored_on", "object": "desk", "type": None, "confidence": None}],
        },
        "coreference_resolutions": [],
        "explanation_state": {"current_topic": None, "active_concept": "puppy", "recent_entities": None},
    })
    ev = NlpAdapter.adapt(raw)
    assert ev.entities[0].name == "puppy"
    assert ev.entities[0].class_name == "object"
    assert ev.relationships[0].object == "desk"
    assert ev.explanation_state is not None and ev.explanation_state.active_concept == "puppy"


# ---------------------------------------------------------------------------
# 3. Concept Synonym Resolution & "missing widget" Rejection
# ---------------------------------------------------------------------------


def test_concept_synonym_normalization_and_missing_widget_rejection(tmp_path):
    # Planner aliases
    assert validate_concept("puppy").identity.canonical_id == "object.dog"
    assert validate_concept("sports car").identity.canonical_id == "object.car"
    assert validate_concept("ferrari").identity.canonical_id == "object.car"
    assert validate_concept("coffee mug").identity.canonical_id == "object.cup"
    assert validate_concept("missing widget").available is False
    # Preserve test_3d_representation.py contract: validate_concept("planet").available stays False
    assert validate_concept("planet").available is False

    # Local3DAssetRetriever with real starter_pack / catalogue.db resolves synonyms cleanly
    cat_db = ROOT / "assets" / "catalogue.db"
    models_dir = ROOT / "assets" / "models"
    if cat_db.is_file() and models_dir.is_dir():
        retriever = Local3DAssetRetriever(database_path=cat_db, models_dir=models_dir)
        for spoken, expected_any in (
            ("puppy", ("dog",)),
            ("kitten", ("cat",)),
            ("sports car", ("sports car",)),
            ("ferrari", ("sports car",)),
            ("coffee mug", ("coffee mug",)),
            ("planetary system", ("solar system",)),
        ):
            res = retriever.retrieve(spoken)
            assert res.success is True, f"Expected synonym retrieval for {spoken!r}: {res.diagnostic}"
            assert res.metadata["name"].lower() in expected_any

        assert retriever.retrieve("missing widget").success is False

    # Full GenerationEngine check: synonyms succeed, "missing widget" and bare "planet" fail cleanly
    store = ConceptAssetStore(asset_dir=tmp_path)
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path,
        asset_pack_dir=ROOT / "assets" / "models",
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    try:
        for concept in ("puppy", "sports car", "ferrari", "coffee mug"):
            job = gen.request_generation(GenerationRequest(concept=concept, visual_id=f"vis_{concept.replace(' ', '_')}"))
            assert job.status == JobState.READY, f"{concept} failed: {job.error}"

        for bad_concept in ("missing widget", "planet"):
            bad_job = gen.request_generation(GenerationRequest(concept=bad_concept, visual_id=f"bad_{bad_concept.replace(' ', '_')}"))
            assert bad_job.status == JobState.FAILED
            assert bad_job.result.metadata["representation_fidelity"] == "unavailable"
    finally:
        gen.shutdown(wait=True)

    # Procedural-only engine still rejects missing widget
    proc_engine = InstantRepresentationEngine(library_dir=tmp_path / "empty_models")
    try:
        with pytest.raises(RepresentationUnavailableError):
            proc_engine.get_or_create_representation("missing widget")
    finally:
        proc_engine.shutdown()


# ---------------------------------------------------------------------------
# 4. Thread-Safe Whisper & LiveMirrorSession.transcribe_audio_bytes()
# ---------------------------------------------------------------------------


def test_whisper_transcribe_lock_prevents_concurrent_model_races():
    asr = _make_mock_transcriber("Imagine a dog on my hand")
    audio = np.ones(8000, dtype=np.float32) * 0.2
    results: list[str] = []
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            txt, _ = asr.transcribe(audio, beam_size=5)
            results.append(txt)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert errors == []
    assert len(results) == 6
    assert all(r == "Imagine a dog on my hand" for r in results)
    assert asr.model.max_concurrent == 1


def test_session_transcribe_audio_bytes_pcm16_resample_float32_and_errors(tmp_path):
    store = ConceptAssetStore(asset_dir=tmp_path)
    cat_db = ROOT / "assets" / "catalogue.db"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path,
        asset_pack_dir=ROOT / "assets" / "models",
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
    )
    session.start()
    try:
        # 1. Unready Whisper returns clear error
        unready_res = session.transcribe_audio_bytes(_make_pcm16_wav(np.ones(4000, dtype=np.float32) * 0.1))
        assert unready_res["ok"] is False
        assert "not loaded" in unready_res["error"].lower()

        # Attach mocked WhisperTranscriber
        asr = _make_mock_transcriber("Imagine a dog on my hand")
        session.asr = asr

        # 2. Invalid WAV rejected cleanly
        for bad in (b"", b"NOT_A_WAV", b"RIFF\x10\x00\x00\x00WAVEfmt "):
            bad_res = session.transcribe_audio_bytes(bad)
            assert bad_res["ok"] is False
            assert bad_res["error"]

        # 3. Valid 16kHz PCM16 WAV routes through _on_whisper_text -> Imagine a dog on my hand
        t = np.arange(8000, dtype=np.float32) / 16000.0
        tone_16k = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        res_16k = session.transcribe_audio_bytes(_make_pcm16_wav(tone_16k, sample_rate=16000, channels=1))
        assert res_16k == {
            "ok": True,
            "transcript": "Imagine a dog on my hand",
            "pipeline_status": "deterministic",
        }
        snap = session.get_state_snapshot()
        assert snap["active_concept"] == "dog"
        assert snap["plan"]["action"] == "CREATE"
        assert snap["plan"]["spatial"]["anchor_type"] == AnchorType.HAND.value

        # 4. Non-16kHz stereo PCM16 WAV (48kHz, 2ch) resamples to 16kHz mono and routes follow-up
        asr.model.calls.clear()
        asr_follow = _make_mock_transcriber("Move it there")
        session.asr = asr_follow
        t_48k = np.arange(24000, dtype=np.float32) / 48000.0  # 0.5s at 48kHz
        tone_48k = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_48k)
        res_48k = session.transcribe_audio_bytes(_make_pcm16_wav(tone_48k, sample_rate=48000, channels=2))
        assert res_48k["ok"] is True
        assert res_48k["transcript"] == "Move it there"
        assert res_48k["pipeline_status"] == "deterministic"
        assert asr_follow.model.calls[-1]["len"] == 8000  # 0.5s * 16kHz
        snap_move = session.get_state_snapshot()
        assert snap_move["plan"]["action"] == "MOVE"
        assert snap_move["plan"]["spatial"]["anchor_type"] == AnchorType.POINTING.value

        # 5. IEEE float32 WAV decodes cleanly too
        asr_f32 = _make_mock_transcriber("Put a coffee mug on the desk")
        session.asr = asr_f32
        res_f32 = session.transcribe_audio_bytes(_make_float32_wav(tone_16k, sample_rate=16000, channels=1))
        assert res_f32["ok"] is True
        assert res_f32["transcript"] == "Put a coffee mug on the desk"
        assert session.get_state_snapshot()["active_concept"] == "coffee mug"
        assert session.get_state_snapshot()["vision"]["anchor_mode"] == "desk"
    finally:
        session.stop()


def test_whisper_hallucination_guard_allows_real_object_phrases():
    for phrase in (
        "Imagine a dog on my hand",
        "Show me a red Ferrari",
        "Put a puppy on the desk",
        "Explain photosynthesis",
        "Move it there",
        "Put it here",
        "Coffee mug",
        "Solar system",
    ):
        assert is_hallucinated_transcript(phrase, DEFAULT_WHISPER_PROMPT) is False


def test_http_post_mirror_audio_end_to_end(tmp_path):
    import urllib.request

    store = ConceptAssetStore(asset_dir=tmp_path)
    cat_db = ROOT / "assets" / "catalogue.db"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path,
        asset_pack_dir=ROOT / "assets" / "models",
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
    )
    session.asr = _make_mock_transcriber("Imagine a dog on my hand")
    session.start()

    srv = MirrorHttpServer(("127.0.0.1", 0), session=session, static_dir=tmp_path, assets_dir=ROOT / "assets")
    port = srv.server_address[1]
    t_srv = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_srv.start()
    try:
        t = np.arange(8000, dtype=np.float32) / 16000.0
        wav_bytes = _make_pcm16_wav(0.2 * np.sin(2.0 * np.pi * 220.0 * t), sample_rate=16000, channels=1)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/mirror/audio",
            data=wav_bytes,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["transcript"] == "Imagine a dog on my hand"
        assert body["pipeline_status"] == "deterministic"
        assert body["state"]["active_concept"] == "dog"
        assert body["state"]["plan"]["action"] == "CREATE"

        # Verify SSE /api/events sends Connection: close consistent with close_connection = True
        sse_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/events", method="GET")
        with urllib.request.urlopen(sse_req, timeout=5.0) as sse_resp:
            assert sse_resp.status == 200
            assert sse_resp.headers.get("Connection", "").lower() == "close"
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        t_srv.join(timeout=2.0)


def test_repeat_unavailable_concept_preserves_error_in_livestate_and_runtime(tmp_path):
    from integration.runtime.multimodal_runtime import MultimodalRuntime
    from integration_live_demo import LiveState

    store = ConceptAssetStore(asset_dir=tmp_path)
    gen = GenerationEngine(asset_store=store, asset_dir=tmp_path)
    runtime = MultimodalRuntime()
    live_state = LiveState(generation_engine=gen)
    try:
        payload1 = parse_simple_command("show me missing widget")
        assert payload1 is not None
        plan1 = runtime.process_nlp_update(json.dumps(payload1))
        assert plan1 is not None and plan1.action == ActionType.CREATE
        live_state.update_plan(plan1)
        assert live_state.active_visual_id is None
        assert isinstance(live_state.generation_error, str) and live_state.generation_error.strip()
        assert "missing widget" in live_state.generation_error.lower()

        # Repeating the same unavailable concept without external visual_state pruning
        # triggers ActionType.UPDATE from VisualPlanner; LiveState must NOT clear generation_error.
        payload2 = parse_simple_command("show me missing widget")
        assert payload2 is not None
        plan2 = runtime.process_nlp_update(json.dumps(payload2))
        assert plan2 is not None and plan2.action == ActionType.UPDATE
        live_state.update_plan(plan2)
        assert live_state.active_visual_id is None
        assert isinstance(live_state.generation_error, str) and live_state.generation_error.strip()
        assert "missing widget" in live_state.generation_error.lower()
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_repeat_unavailable_concept_preserves_error_in_live_mirror_session(tmp_path):
    store = ConceptAssetStore(asset_dir=tmp_path)
    gen = GenerationEngine(asset_store=store, asset_dir=tmp_path)
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
    )
    session.start()
    try:
        snap1 = session.submit_command("missing widget")
        assert snap1["plan"]["action"] == "CREATE"
        assert snap1["active_visual_id"] is None
        assert isinstance(snap1["generation_error"], str) and snap1["generation_error"].strip()
        assert "missing widget" in snap1["generation_error"].lower()
        assert "missing_widget" not in session.runtime.engine.visual_state.active_visuals

        snap2 = session.submit_command("missing widget")
        assert snap2["plan"]["action"] == "CREATE"
        assert snap2["active_visual_id"] is None
        assert isinstance(snap2["generation_error"], str) and snap2["generation_error"].strip()
        assert "missing widget" in snap2["generation_error"].lower()
        assert "missing_widget" not in session.runtime.engine.visual_state.active_visuals
    finally:
        session.stop()
