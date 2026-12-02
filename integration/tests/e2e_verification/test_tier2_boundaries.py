"""
Tier 2 — Boundary & Corner Cases (F1–F7, >= 5 tests per feature, >= 35 tests).

Covers boundary values, error handling, malformed inputs, concurrency races,
and hostile environment conditions per ORIGINAL_REQUEST.md and PROJECT.md.
"""
from __future__ import annotations

import ast
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from .conftest import (
    CATALOGUE_DB,
    MODELS_DIR,
    REPO_ROOT,
    StubSceneBuilder,
    SyntheticCamera,
    is_final_asr_event,
    load_wav_int16,
    make_nlp_json,
    make_scene_state,
    normalize_asr_text,
    pad_pcm_silence,
    pcm_int16_to_float32,
    stream_pcm_and_collect,
    validate_nlp_state_schema,
)


# ===========================================================================
# F1 — Speech / ASR Boundaries
# ===========================================================================

def test_f1_boundary_leading_silence_across_065s_threshold(
    speech_wav_cache, make_streaming_transcriber
):
    """F1 boundary: 0.70s leading silence crosses the 0.6s buffer window; onset 'display' must survive."""
    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.70, trailing_sec=0.90, sample_rate=sr)
    wt = make_streaming_transcriber()
    events = stream_pcm_and_collect(wt, padded, timeout=15.0)

    finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
    assert finals, f"No final event with 0.70s leading silence: {events!r}"
    norm = normalize_asr_text(finals[-1]["text"])
    assert "display" in norm and "animal" in norm, f"Clipped after 0.70s silence: {finals[-1]!r}"
    assert "we have" not in norm


def test_f1_boundary_low_amplitude_quiet_speech_onset(speech_wav_cache, shared_whisper_model):
    """F1 boundary: Low-amplitude quiet speech (RMS ~0.012) with 0.65s leading silence still decodes cleanly."""
    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    raw_rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
    scale = 0.012 / max(raw_rms, 1e-6)
    padded = pad_pcm_silence(pcm, leading_sec=0.65, trailing_sec=0.75, sample_rate=sr, amplitude_scale=scale)

    text, _ = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    norm = normalize_asr_text(text)
    assert "display" in norm and "animal" in norm, f"Quiet speech failed: {text!r}"


def test_f1_boundary_pure_silence_produces_no_hallucinated_command(
    shared_whisper_model, make_streaming_transcriber
):
    """F1 boundary: Pure silence / sub-threshold noise produces no hallucinated Mirror command."""
    silence_f32 = np.zeros(16000 * 2, dtype=np.float32)
    text, _ = shared_whisper_model.transcribe(silence_f32, beam_size=5)
    norm = normalize_asr_text(text)
    for forbidden in ("display", "animal", "oxygen", "remove", "rotate"):
        assert forbidden not in norm, f"Hallucinated {forbidden!r} on silence: {text!r}"

    wt = make_streaming_transcriber()
    silence_i16 = np.zeros(16000 * 2, dtype=np.int16)
    events = stream_pcm_and_collect(wt, silence_i16, timeout=4.0)
    combined = normalize_asr_text(" ".join(ev.get("text", "") for ev in events))
    for forbidden in ("display", "animal", "oxygen", "remove", "rotate"):
        assert forbidden not in combined, f"Streaming hallucinated {forbidden!r} on silence: {events!r}"


def test_f1_boundary_dc_offset_audio_transcribes_cleanly(speech_wav_cache, shared_whisper_model):
    """F1 boundary: Audio with a +1200 int16 DC offset still decodes 'display oxygen' cleanly."""
    pcm, sr = load_wav_int16(speech_wav_cache("display oxygen"))
    padded = pad_pcm_silence(pcm, leading_sec=0.60, trailing_sec=0.75, sample_rate=sr, dc_offset=1200)
    text, _ = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    norm = normalize_asr_text(text)
    assert "display" in norm and "oxygen" in norm, f"DC offset broke ASR: {text!r}"


def test_f1_boundary_long_multi_clause_command(speech_wav_cache, shared_whisper_model):
    """F1 boundary: Longer multi-clause command preserves all key tokens."""
    phrase = "display DNA on my hand and then make it rotate"
    pcm, sr = load_wav_int16(speech_wav_cache(phrase))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
    text, _ = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    norm = normalize_asr_text(text)
    for tok in ("display", "dna", "hand", "rotate"):
        assert tok in norm, f"Missing token {tok!r} in multi-clause ASR output {text!r}"


# ===========================================================================
# F2 — NLP Fast-Path & LLM Routing Boundaries
# ===========================================================================

def test_f2_boundary_empty_and_whitespace_input():
    """F2 boundary: Empty and whitespace-only utterances produce None and emit nothing to queues."""
    from extraction.fast_processor import FastProcessor, parse_simple_command

    for blank in ("", "   ", "\t\n  "):
        assert parse_simple_command(blank) is None

    text_q: queue.Queue = queue.Queue()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    fp = FastProcessor()
    fp.start_processing(text_q, nlp_q, ui_q)
    try:
        text_q.put({"text": "   ", "is_partial": False})
        time.sleep(0.25)
        assert nlp_q.empty()
        assert ui_q.empty()
    finally:
        fp.stop_processing()


def test_f2_boundary_malformed_and_casual_chatter(isolated_nlp_outputs, monkeypatch):
    """F2 boundary: Casual chatter is skipped by FastProcessor and yields valid schema without action."""
    import ollama
    from extraction.fast_processor import parse_simple_command
    from extraction.qwen_extractor import QwenExtractor

    assert parse_simple_command("hey how is the weather today") is None
    assert parse_simple_command("uh um okay") is None

    monkeypatch.setattr(ollama, "chat", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))
    qe = QwenExtractor()
    state, _ = qe.extract("hey how is the weather today", "", is_partial=False)
    validate_nlp_state_schema(state)


def test_f2_boundary_negation_and_conjunction_rejected_by_fast_path():
    """F2 boundary: Negations, conjunctions, and relative directions are rejected by parse_simple_command."""
    from extraction.fast_processor import parse_simple_command

    for phrase in (
        "do not display animal",
        "don't remove dog",
        "display dog and cat",
        "move it to the left",
        "put apple above desk",
    ):
        assert parse_simple_command(phrase) is None, f"Should defer to deep NLP: {phrase!r}"


def test_f2_boundary_stale_nlp_queue_coalescing_latest_wins(isolated_nlp_outputs, monkeypatch):
    """
    F2 (PROJECT.md Feature #4): When multiple utterances pile up in nlp_queue while Ollama
    is busy, QwenExtractor must coalesce stale backlog so the latest utterance wins promptly.
    """
    import ollama
    from extraction.qwen_extractor import QwenExtractor

    calls = []

    def _slow_ollama_chat(model, messages, **kwargs):
        user_msg = messages[-1]["content"]
        calls.append(user_msg)
        time.sleep(0.35)
        payload = {
            "speaker_activity": [{"intent": "explaining", "confidence": 0.9}],
            "semantic_graph": {
                "entities": [{"id": "latest_topic", "name": "photosynthesis" if "photosynthesis" in user_msg else "gravity", "class": "object", "status": "new_explicit"}],
                "relationships": [],
                "quantities": [],
            },
            "explicit_information": [],
            "inferred_information": [],
            "coreference_resolutions": [],
            "explanation_state": {"current_topic": "science", "active_concept": "science", "recent_entities": []},
        }
        return {"message": {"content": json.dumps(payload)}}

    monkeypatch.setattr(ollama, "chat", _slow_ollama_chat)
    qe = QwenExtractor()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    qe.start_processing(nlp_q, ui_q)
    try:
        t_start = time.perf_counter()
        nlp_q.put({"text": "explain gravity", "correlation_id": "u1", "enqueued_ns": time.perf_counter_ns()})
        time.sleep(0.05)  # allow worker to pull u1
        for idx, txt in enumerate(("explain tide", "explain wind", "explain rain", "explain photosynthesis"), start=2):
            nlp_q.put({"text": txt, "correlation_id": f"u{idx}", "enqueued_ns": time.perf_counter_ns()})

        deadline = time.monotonic() + 3.0
        results = []
        while time.monotonic() < deadline:
            try:
                ev = ui_q.get(timeout=0.1)
                results.append(ev)
                if ev.get("correlation_id") == "u5":
                    break
            except queue.Empty:
                pass
        elapsed = time.perf_counter() - t_start
        assert any(r.get("correlation_id") == "u5" for r in results), f"Never processed latest u5: {results!r}"
        assert len(calls) <= 2, f"Stale backlog was NOT coalesced; processed {len(calls)}/5 utterances"
        assert elapsed < 1.2, f"Coalesced queue took too long: {elapsed:.2f}s"
    finally:
        qe.stop_processing()


def test_f2_boundary_ollama_unreachable_offline_fallback(isolated_nlp_outputs, monkeypatch):
    """F2 boundary: Unreachable Ollama daemon returns valid fallback state quickly without raising."""
    import ollama
    from extraction.qwen_extractor import QwenExtractor

    monkeypatch.setattr(ollama, "chat", lambda *a, **k: (_ for _ in ()).throw(OSError("Connection refused")))
    qe = QwenExtractor()
    t0 = time.perf_counter()
    state, _ = qe.extract("display animal", "", is_partial=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    validate_nlp_state_schema(state)


# ===========================================================================
# F3 — Multimodal Fusion & VisualPlanner Boundaries
# ===========================================================================

def test_f3_boundary_anchor_only_utterance_emits_no_bogus_asset():
    """F3 boundary: Anchor-only phrase ('on my hand') without object must NOT create a 'hand' visual."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    plan = rt.process_nlp_update(
        make_nlp_json(
            "on my hand",
            intent="demonstrating",
            entities=[{"id": "hand", "name": "hand", "class": "spatial_anchor", "status": "new_explicit"}],
        )
    )
    assert plan.action == ActionType.NONE, f"Created bogus anchor asset: {plan}"


def test_f3_boundary_remove_when_nothing_active_returns_none():
    """F3 boundary: REMOVE when no visual is active yields ActionType.NONE."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    plan = rt.process_nlp_update(
        make_nlp_json(
            "remove animal",
            intent="instructing",
            entities=[{"id": "animal", "name": "animal", "class": "object", "status": "new_explicit"}],
        )
    )
    assert plan.action == ActionType.NONE


def test_f3_boundary_update_and_move_on_nonexistent_visual_returns_none():
    """F3 boundary: MOVE or ANIMATE with unresolved coreference and no active visual returns ActionType.NONE."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    for text in ("move it onto the table", "make it rotate"):
        plan = rt.process_nlp_update(make_nlp_json(text, intent="instructing", corefs=[]))
        assert plan.action == ActionType.NONE


def test_f3_boundary_low_viz_intent_casual_suppressed():
    """F3 boundary: LOW_VIZ_INTENTS ('casual') suppresses visualization even with concrete entities."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    plan = rt.process_nlp_update(
        make_nlp_json(
            "I saw a dog yesterday",
            intent="casual",
            entities=[{"id": "dog", "name": "dog", "class": "animal", "status": "new_explicit"}],
        )
    )
    assert plan.action == ActionType.NONE


def test_f3_boundary_duplicate_rapid_create_transitions_to_update():
    """F3 boundary: Rapid duplicate 'display dog' emits CREATE then UPDATE reusing same visual_id."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    p1 = rt.process_nlp_update(
        make_nlp_json("display dog", entities=[{"id": "dog", "name": "dog", "class": "object", "status": "new_explicit"}])
    )
    p2 = rt.process_nlp_update(
        make_nlp_json("display dog", entities=[{"id": "dog", "name": "dog", "class": "object", "status": "new_explicit"}])
    )
    assert p1.action == ActionType.CREATE
    assert p2.action == ActionType.UPDATE
    assert p2.visual_id == p1.visual_id


# ===========================================================================
# F4 — Window & Display Loop Boundaries
# ===========================================================================

def test_f4_boundary_camera_frame_none_stalls_during_run(isolated_live_demo_env, monkeypatch):
    """F4 boundary: Repeated frame_data=None stalls during integration_live_demo.run() do not hang or exit early."""
    demo = isolated_live_demo_env["demo"]
    trace_path = isolated_live_demo_env["trace_path"]

    monkeypatch.setattr(
        demo,
        "Camera",
        lambda *a, **k: SyntheticCamera(none_burst_start=12, none_every=4, frame_delay_sec=0.01),
    )
    monkeypatch.setattr(demo, "SceneBuilder", lambda *a, **k: StubSceneBuilder())
    monkeypatch.setattr(
        demo,
        "_nlp_thread",
        lambda mic_device, model_name, runtime, live_state, stop_event, trace: stop_event.wait(1.0),
    )

    rc = demo.run(timeout=1.1, show_hud=False)
    assert rc == 0
    assert trace_path.is_file()
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert any('"frame_ready_for_display"' in ln for ln in lines)


def test_f4_boundary_2d_grayscale_asset_image_does_not_crash_render(tmp_path):
    """F4 boundary: 2D grayscale (ndim == 2) asset image renders inside render_box_and_asset without IndexError."""
    from MagicMirror_Visualisation.src.perception.assets import ConceptAssetStore, render_box_and_asset

    store = ConceptAssetStore(asset_dir=tmp_path)
    gray = np.full((64, 64), 180, dtype=np.uint8)
    asset = store.register_asset("grayscale_icon", image_or_path=gray)
    frame = np.full((360, 640, 3), 50, dtype=np.uint8)
    render_box_and_asset(frame, bbox=(0.25, 0.25, 0.75, 0.75), concept_label="grayscale_icon", asset=asset)
    assert frame.shape == (360, 640, 3)


def test_f4_boundary_unavailable_concept_120_frames_no_stall_or_crash(tmp_path):
    """F4 boundary: Missing concepts ('planet', 'head') across 120 frames must not crash or stall on disk stat."""
    import integration_live_demo as demo
    from MagicMirror_Visualisation.src.perception.assets import ConceptAssetStore

    store = ConceptAssetStore(asset_dir=tmp_path)
    scene = make_scene_state(hand_available=True)
    frame = np.full((480, 640, 3), 70, dtype=np.uint8)

    t0 = time.perf_counter()
    for i in range(120):
        concept = "planet" if i % 2 == 0 else "head"
        demo._draw_visual_opportunity(frame, scene, concept_label=concept, asset_store=store)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"120 missing-concept frames took too long: {elapsed:.2f}s"


def test_f4_boundary_zero_area_and_oob_bbox_clamped_safely(isolated_generation_engine):
    """F4 boundary: Zero-area and out-of-bounds bboxes are clamped cleanly without OpenCV errors."""
    import integration_live_demo as demo
    from MagicMirror_Visualisation.src.perception.assets import render_box_and_asset
    from integration.generation import GenerationRequest

    engine, store = isolated_generation_engine
    engine.request_generation(GenerationRequest(concept="apple", visual_id="vis_apple"))
    asset = store.get_asset("apple")

    for bad_bbox in ((0.99, 0.99, 0.99, 0.99), (-0.5, -0.5, 1.5, 1.5), (0.0, 0.0, 0.01, 0.01)):
        frame = np.full((360, 640, 3), 80, dtype=np.uint8)
        render_box_and_asset(frame, bbox=bad_bbox, concept_label="apple", asset=asset)
        scene = make_scene_state(hand_available=True, bbox=bad_bbox)
        demo._draw_visual_opportunity(frame, scene, concept_label="apple", asset_store=store)


def test_f4_boundary_rapid_create_remove_interleaving_thread_safety(isolated_generation_engine):
    """F4 boundary: Concurrent CREATE/REMOVE plan mutations and display rendering are thread-safe."""
    import integration_live_demo as demo
    from integration.multimodal_fusion.schemas import ActionType, VisualPlan

    engine, store = isolated_generation_engine
    state = demo.LiveState(generation_engine=engine)
    scene = make_scene_state(hand_available=True)
    errors = []
    stop = threading.Event()

    def _mutator():
        try:
            for i in range(60):
                if stop.is_set():
                    break
                concept = "dog" if i % 2 == 0 else "apple"
                state.update_plan(
                    VisualPlan(
                        event_id=f"c_{i}",
                        timestamp=time.time(),
                        action=ActionType.CREATE,
                        visual_id=f"vis_{i % 3}",
                        concept=concept,
                        reason="soak",
                    )
                )
                state.update_plan(
                    VisualPlan(
                        event_id=f"r_{i}",
                        timestamp=time.time(),
                        action=ActionType.REMOVE,
                        visual_id=f"vis_{i % 3}",
                        concept=concept,
                        reason="soak",
                    )
                )
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=_mutator, daemon=True)
    worker.start()
    try:
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        for _ in range(120):
            _, _, _, _, _, _, active_concept = state.snapshot()
            demo._draw_visual_opportunity(frame, scene, concept_label=active_concept, asset_store=store)
    except Exception as exc:
        errors.append(exc)
    finally:
        stop.set()
        worker.join(timeout=5.0)

    assert not errors, f"Thread-safety failure during CREATE/REMOVE interleaving: {errors!r}"


# ===========================================================================
# F5 — Asset Resolution & Cache Boundaries
# ===========================================================================

def test_f5_boundary_exact_fidelity_rejects_unavailable_concepts(isolated_generation_engine):
    """F5 boundary: Uncatalogued concepts fail with JobState.FAILED and representation_fidelity='unavailable'."""
    from integration.generation import GenerationRequest, JobState

    engine, _ = isolated_generation_engine
    for bad_concept in ("planet", "red sphere", "unlisted widget", "missing widget"):
        job = engine.request_generation(GenerationRequest(concept=bad_concept, visual_id=f"v_{bad_concept}"))
        assert job.status == JobState.FAILED, f"{bad_concept!r} unexpectedly succeeded"
        assert job.result is not None
        assert job.result.metadata.get("representation_fidelity") == "unavailable"


def test_f5_boundary_case_and_whitespace_normalization(isolated_generation_engine):
    """F5 boundary: Case variations and surrounding whitespace resolve identically."""
    from integration.generation import GenerationRequest, JobState

    engine, _ = isolated_generation_engine
    for variant in ("  DNA  ", "OxYgEn", "  ApPlE "):
        job = engine.request_generation(GenerationRequest(concept=variant, visual_id=f"vis_{variant.strip()}"))
        assert job.status == JobState.READY, f"Normalization failed for {variant!r}: {job.error}"


def test_f5_boundary_repeated_fresh_visual_id_cache_hits_under_5ms(isolated_generation_engine):
    """F5 boundary: Repeated get_or_create_representation with distinct visual_ids hits in-memory cache < 5 ms."""
    engine, _ = isolated_generation_engine
    ie = engine.instant_engine

    # Cold load
    ie.get_or_create_representation("DNA", visual_id="vis_cold")

    for i in range(4):
        _, lat_ms = ie.get_or_create_representation("DNA", visual_id=f"vis_fresh_{i}")
        assert lat_ms < 5.0, f"Fresh visual_id #{i} missed cache: {lat_ms:.2f} ms"


def test_f5_boundary_isolated_empty_dir_procedural_and_unavailable(tmp_path):
    """F5 boundary: Without curated GLBs, procedural templates resolve while exact-asset concepts reject cleanly."""
    from integration.generation.instant_engine import (
        InstantRepresentationEngine,
        RepresentationUnavailableError,
    )

    ie = InstantRepresentationEngine(library_dir=tmp_path)
    try:
        m_apple, _ = ie.get_or_create_representation("apple", visual_id="v_apple")
        m_water, _ = ie.get_or_create_representation("water molecule", visual_id="v_water")
        assert m_apple.total_triangles() > 0
        assert m_water.total_triangles() > 0

        for unavail in ("unlisted widget", "oxygen atom", "Jupiter"):
            with pytest.raises(RepresentationUnavailableError):
                ie.get_or_create_representation(unavail, visual_id=f"v_{unavail}")
    finally:
        ie.shutdown()


def test_f5_boundary_invalid_empty_concept_raises_value_error(isolated_generation_engine):
    """F5 boundary: Empty, whitespace, and sentinel concepts raise ValueError."""
    from integration.generation import GenerationRequest

    engine, _ = isolated_generation_engine
    for bad in ("", "   ", "none", "—"):
        with pytest.raises(ValueError):
            engine.request_generation(GenerationRequest(concept=bad))
        with pytest.raises(ValueError):
            engine.instant_engine.get_or_create_representation(bad)


# ===========================================================================
# F6 — Animation & Renderer3D Boundaries
# ===========================================================================

def test_f6_boundary_pause_resume_stop_freeze_and_unfreeze_transforms():
    """F6 boundary: pause() freezes Model3D transforms, resume() resumes, and stop() halts."""
    from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
    from integration.generation.model3d import load_glb

    model = load_glb(MODELS_DIR / "animals" / "dog.glb")
    ae = AnimationEngine()
    ae.register("vis_dog", model)
    ae.start("vis_dog", AnimationConfig(type=AnimationType.ROTATE, speed=2.0))

    assert ae.pause("vis_dog") is True
    p0 = [m.copy() for _, m in model.get_all_meshes_with_transforms(t=0.5)]
    p1 = [m.copy() for _, m in model.get_all_meshes_with_transforms(t=1.8)]
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(p0, p1)), "Paused animation still mutated transforms"

    assert ae.resume("vis_dog") is True
    r0 = [m.copy() for _, m in model.get_all_meshes_with_transforms(t=0.0)]
    r1 = [m.copy() for _, m in model.get_all_meshes_with_transforms(t=0.8)]
    assert any(not np.allclose(a, b, atol=1e-4) for a, b in zip(r0, r1)), "Resumed animation stayed frozen"

    assert ae.stop("vis_dog") is True
    assert "vis_dog" not in ae._active_tracks


def test_f6_boundary_stop_animation_type_leaves_static_transforms():
    """F6 boundary: AnimationConfig(type=AnimationType.STOP) produces static transforms without error."""
    from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
    from integration.generation.model3d import load_glb

    model = load_glb(MODELS_DIR / "animals" / "dog.glb")
    ae = AnimationEngine()
    ae.register("vis_dog", model)
    ae.start("vis_dog", AnimationConfig(type=AnimationType.STOP))
    m0 = [m.copy() for _, m in model.get_all_meshes_with_transforms(t=0.0)]
    m1 = [m.copy() for _, m in model.get_all_meshes_with_transforms(t=1.0)]
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(m0, m1))


def test_f6_boundary_model3d_cleanup_on_remove(isolated_generation_engine):
    """F6 boundary: remove_representation clears active visual, animation track, and asset store."""
    from integration.generation import GenerationRequest
    from integration.generation.animation_engine import AnimationConfig, AnimationType

    engine, store = isolated_generation_engine
    engine.request_generation(GenerationRequest(concept="dog", visual_id="vis_dog"))
    engine.animate_representation("vis_dog", AnimationConfig(type=AnimationType.ROTATE))
    assert "vis_dog" in engine.instant_engine._active_visuals
    assert "vis_dog" in engine.instant_engine.animation_engine._active_tracks

    engine.remove_representation("vis_dog")
    assert "vis_dog" not in engine.instant_engine._active_visuals
    assert "vis_dog" not in engine.instant_engine.animation_engine._active_tracks
    assert not store.has_valid_asset("dog")


def test_f6_boundary_tiny_and_oob_bbox_software_renderer():
    """F6 boundary: Tiny sub-8px viewport returns False; oversized OOB bbox clamps cleanly."""
    from integration.generation.model3d import load_glb
    from integration.generation.renderer3d import SoftwareRenderer3D

    renderer = SoftwareRenderer3D()
    model = load_glb(MODELS_DIR / "animals" / "dog.glb")

    tiny_canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    assert renderer.render(tiny_canvas, model, bbox=(0.5, 0.5, 0.501, 0.501), pad=4) is False

    oob_canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    ok = renderer.render(oob_canvas, model, bbox=(-0.2, -0.2, 1.2, 1.2), t=0.2)
    assert isinstance(ok, bool)


def test_f6_boundary_2d_fallback_alpha_compositing_edge_clipping():
    """F6 boundary: BGRA asset inside edge-clipping bbox clips cleanly without shape errors."""
    from MagicMirror_Visualisation.src.perception.assets import ConceptAsset, render_box_and_asset

    bgra = np.full((200, 200, 4), 200, dtype=np.uint8)
    asset = ConceptAsset(concept="edge_badge", image=bgra, status="ready")
    frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    render_box_and_asset(frame, bbox=(0.85, 0.85, 1.05, 1.05), concept_label="edge_badge", asset=asset)
    assert frame.shape == (240, 320, 3)


# ===========================================================================
# F7 — Zero Paid APIs / R4 Boundaries
# ===========================================================================

def test_f7_boundary_hostile_injected_keys_do_not_trigger_paid_providers_in_3d_pipeline(
    monkeypatch, isolated_generation_engine
):
    """F7 boundary: Even if BFL_API_KEY/GEMINI_API_KEY exist in env, 3D pipeline never invokes paid APIs."""
    from extraction.fast_processor import parse_simple_command
    from integration.generation import GenerationRequest, JobState
    from integration.generation.providers.flux_cloud import FluxCloudProvider
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    monkeypatch.setenv("BFL_API_KEY", "hostile_dummy_key")
    monkeypatch.setenv("GEMINI_API_KEY", "hostile_dummy_gemini")
    monkeypatch.setitem(sys.modules, "google.genai", None)

    flux_calls = []
    monkeypatch.setattr(
        FluxCloudProvider,
        "generate",
        lambda self, req: (_ for _ in ()).throw(AssertionError("FluxCloudProvider.generate called")),
    )
    monkeypatch.setattr(
        FluxCloudProvider,
        "edit",
        lambda self, req: (_ for _ in ()).throw(AssertionError("FluxCloudProvider.edit called")),
    )

    engine, _ = isolated_generation_engine
    rt = MultimodalRuntime()
    nlp_state = parse_simple_command("display animal")
    plan = rt.process_nlp_update(json.dumps(nlp_state))
    job = engine.request_generation(GenerationRequest(concept=plan.concept, visual_id=plan.visual_id))
    assert job.status == JobState.READY
    assert not flux_calls


def test_f7_boundary_non_loopback_socket_blocked_for_uncached_2d_fallback(
    r4_network_and_paid_api_guard, isolated_generation_engine
):
    """F7 boundary: Uncached 2D fallback executes purely locally with zero non-loopback sockets."""
    from integration.generation import GenerationMode, GenerationRequest, JobState

    engine, _ = isolated_generation_engine
    job = engine.request_generation(
        GenerationRequest(
            concept="solar diagram",
            visual_id="v_2d_local",
            prefer_3d=False,
            mode=GenerationMode.TEXT_TO_IMAGE,
        )
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = engine.get_job_status("solar diagram")
        if cur and cur.status in (JobState.READY, JobState.FAILED):
            job = cur
            break
        time.sleep(0.05)

    assert job.status == JobState.READY
    assert not r4_network_and_paid_api_guard["violations"]
    assert not r4_network_and_paid_api_guard["flux_calls"]


def test_f7_boundary_static_check_no_gemini_extractor_import_in_integration():
    """F7 boundary: integration_live_demo.py and integration/ never import gemini_extractor or google.genai."""
    targets = [REPO_ROOT / "integration_live_demo.py"] + [
        p for p in (REPO_ROOT / "integration").rglob("*.py")
        if "e2e_verification" not in p.parts
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "gemini_extractor" not in alias.name, f"Forbidden import in {path}: {alias.name}"
                    assert not alias.name.startswith("google.genai"), f"Forbidden import in {path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "gemini_extractor" not in mod, f"Forbidden import in {path}: {mod}"
                assert not mod.startswith("google.genai"), f"Forbidden import in {path}: {mod}"


def test_f7_boundary_fast_processor_pure_offline_execution(r4_network_and_paid_api_guard, monkeypatch):
    """F7 boundary: FastProcessor executes purely offline even when ollama module is blocked."""
    from extraction.fast_processor import FastProcessor, parse_simple_command

    monkeypatch.setitem(sys.modules, "ollama", None)
    state = parse_simple_command("display oxygen")
    assert state is not None
    assert state["semantic_graph"]["entities"][0]["name"] == "oxygen"

    text_q: queue.Queue = queue.Queue()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    fp = FastProcessor()
    fp.start_processing(text_q, nlp_q, ui_q)
    try:
        text_q.put({"text": "display oxygen", "is_partial": False, "correlation_id": "off_1"})
        deadline = time.monotonic() + 2.0
        got = None
        while time.monotonic() < deadline:
            try:
                ev = ui_q.get(timeout=0.1)
                if ev.get("type") == "nlp_update":
                    got = ev
                    break
            except queue.Empty:
                pass
        assert got is not None and got["state"]["semantic_graph"]["entities"][0]["name"] == "oxygen"
    finally:
        fp.stop_processing()


def test_f7_boundary_whisper_local_only_model_loading(
    r4_network_and_paid_api_guard, speech_wav_cache
):
    """F7 boundary: WhisperTranscriber loads from local cache and decodes with external sockets blocked."""
    from asr.whisper_transcriber import WhisperTranscriber

    wt = WhisperTranscriber()
    pcm, sr = load_wav_int16(speech_wav_cache("remove animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
    text, _ = wt.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    norm = normalize_asr_text(text)
    assert "remove" in norm and "animal" in norm
    assert not r4_network_and_paid_api_guard["violations"]
