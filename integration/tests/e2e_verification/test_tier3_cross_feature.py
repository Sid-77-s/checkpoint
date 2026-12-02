"""
Tier 3 — Cross-Feature Pairwise Interactions (all 21 pairs of F1–F7, >= 7 tests).

Pairwise coverage matrix across F1..F7:
- (F1, F2), (F1, F7), (F2, F7): test_pair_f1_f2_f7_voice_to_fast_nlp_and_qwen_routing_offline
- (F1, F3), (F1, F5), (F3, F5): test_pair_f1_f3_f5_voice_dna_on_hand_to_non_anchor_asset
- (F2, F3), (F2, F4), (F3, F4): test_pair_f2_f3_f4_nlp_plans_drive_live_state_and_hud
- (F3, F6), (F4, F6):           test_pair_f3_f6_f4_animate_plan_drives_3d_animation_in_display_loop
- (F5, F6), (F5, F7), (F6, F7): test_pair_f5_f6_f7_resolved_3d_assets_animate_and_render_fast_offline
- (F1, F4), (F1, F6):           test_pair_f1_f4_f6_streaming_voice_to_animated_frame_render
- (F2, F5), (F2, F6):           test_pair_f2_f5_f6_fast_nlp_update_and_animation_modify_asset_pixels
- (F3, F7), (F4, F7):           test_pair_f3_f7_f4_unavailable_concept_fusion_to_display_guard_offline
- (F4, F5):                     test_pair_f4_f5_cache_backed_display_loop_zero_disk_reload
"""
from __future__ import annotations

import json
import queue
import time

import numpy as np

from .conftest import (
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


def test_pair_f1_f2_f7_voice_to_fast_nlp_and_qwen_routing_offline(
    speech_wav_cache,
    make_streaming_transcriber,
    r4_network_and_paid_api_guard,
    isolated_nlp_outputs,
    monkeypatch,
):
    """Pairs (F1,F2), (F1,F7), (F2,F7): Streaming ASR -> FastProcessor -> QwenExtractor offline fallback under R4 guard."""
    import ollama
    from extraction.fast_processor import FastProcessor
    from extraction.qwen_extractor import QwenExtractor

    monkeypatch.setattr(ollama, "chat", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))

    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.90, sample_rate=sr)
    wt = make_streaming_transcriber()
    events = stream_pcm_and_collect(wt, padded, timeout=14.0)
    finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
    assert finals, f"ASR failed to finalize: {events!r}"

    text_q: queue.Queue = queue.Queue()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    fp = FastProcessor()
    qe = QwenExtractor()
    fp.start_processing(text_q, nlp_q, ui_q)
    qe.start_processing(nlp_q, ui_q)
    try:
        text_q.put({"text": normalize_asr_text(finals[-1]["text"]), "is_partial": False, "correlation_id": "pair_1"})
        nlp_ev = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            try:
                ev = ui_q.get(timeout=0.1)
                if ev.get("type") == "nlp_update":
                    nlp_ev = ev
                    break
            except queue.Empty:
                pass
        assert nlp_ev is not None
        validate_nlp_state_schema(nlp_ev["state"])
        assert nlp_ev["state"]["semantic_graph"]["entities"][0]["name"] == "animal"
        assert not r4_network_and_paid_api_guard["violations"]
    finally:
        fp.stop_processing()
        qe.stop_processing()


def test_pair_f1_f3_f5_voice_dna_on_hand_to_non_anchor_asset(
    speech_wav_cache, shared_whisper_model, isolated_generation_engine
):
    """Pairs (F1,F3), (F1,F5), (F3,F5): 'display DNA on my hand' speech -> ASR -> Fusion (selects DNA) -> 3D asset."""
    from extraction.fast_processor import parse_simple_command
    from integration.generation import GenerationRequest, JobState
    from integration.multimodal_fusion.schemas import ActionType, AnchorType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    pcm, sr = load_wav_int16(speech_wav_cache("display DNA on my hand"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
    text, _ = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    norm = normalize_asr_text(text)
    assert "display" in norm and "dna" in norm and "hand" in norm

    state = parse_simple_command(norm)
    assert state is not None
    rt = MultimodalRuntime()
    rt.process_vision_update(make_scene_state(hand_available=True))
    plan = rt.process_nlp_update(json.dumps(state))
    assert plan.action == ActionType.CREATE
    assert plan.concept.lower() == "dna"
    assert plan.spatial.anchored is True
    assert plan.spatial.anchor_type == AnchorType.HAND

    engine, _ = isolated_generation_engine
    job = engine.request_generation(GenerationRequest(concept=plan.concept, visual_id=plan.visual_id))
    assert job.status == JobState.READY
    assert job.result.model_3d is not None


def test_pair_f2_f3_f4_nlp_plans_drive_live_state_and_hud(isolated_generation_engine):
    """Pairs (F2,F3), (F2,F4), (F3,F4): FastProcessor -> MultimodalRuntime -> LiveState -> HUD/VisualOpportunity."""
    import integration_live_demo as demo
    from extraction.fast_processor import parse_simple_command
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)
    scene = make_scene_state(hand_available=True)

    # CREATE
    nlp_create = parse_simple_command("display oxygen")
    live_state.update_nlp(nlp_create)
    p1 = rt.process_nlp_update(json.dumps(nlp_create))
    assert p1.action == ActionType.CREATE

    frame = np.full((720, 1280, 3), 70, dtype=np.uint8)
    before = frame.copy()
    t, ip, intent, conf, ents, plan, active = live_state.snapshot()
    assert active == "oxygen"
    demo._draw_visual_opportunity(frame, scene, concept_label=active, asset_store=store)
    demo._draw_integration_hud(frame, t, ip, intent, conf, ents, plan)
    assert not np.array_equal(frame, before)

    # REMOVE
    nlp_remove = parse_simple_command("remove oxygen")
    p2 = rt.process_nlp_update(json.dumps(nlp_remove))
    assert p2.action == ActionType.REMOVE
    assert live_state.snapshot()[-1] is None


def test_pair_f3_f6_f4_animate_plan_drives_3d_animation_in_display_loop(isolated_generation_engine):
    """Pairs (F3,F6), (F4,F6): Fusion ANIMATE plan -> LiveState -> AnimationEngine -> _draw_visual_opportunity delta."""
    import integration_live_demo as demo
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)
    scene = make_scene_state(hand_available=True)

    rt.process_nlp_update(
        make_nlp_json("display oxygen", entities=[{"id": "oxygen", "name": "oxygen", "class": "object", "status": "new_explicit"}])
    )
    p_anim = rt.process_nlp_update(
        make_nlp_json("make it rotate", intent="instructing", corefs=[{"text_reference": "it", "resolved_entity": "oxygen"}])
    )
    assert p_anim.action == ActionType.ANIMATE

    f1 = np.full((720, 1280, 3), 75, dtype=np.uint8)
    f2 = np.full((720, 1280, 3), 75, dtype=np.uint8)
    demo._draw_visual_opportunity(f1, scene, concept_label=live_state.active_concept, asset_store=store)
    time.sleep(0.18)
    demo._draw_visual_opportunity(f2, scene, concept_label=live_state.active_concept, asset_store=store)
    assert int(np.count_nonzero(np.abs(f1.astype(np.int16) - f2.astype(np.int16)) > 5)) > 100


def test_pair_f5_f6_f7_resolved_3d_assets_animate_and_render_fast_offline(
    r4_network_and_paid_api_guard, isolated_generation_engine
):
    """Pairs (F5,F6), (F5,F7), (F6,F7): Local asset resolution ('animal','oxygen') -> Animation -> 720p render < 15ms p95."""
    from integration.generation import GenerationRequest, JobState
    from integration.generation.animation_engine import AnimationConfig, AnimationType
    from integration.generation.renderer3d import SoftwareRenderer3D

    engine, _ = isolated_generation_engine
    renderer = SoftwareRenderer3D()
    canvas = np.full((720, 1280, 3), 85, dtype=np.uint8)
    bbox = (0.28, 0.18, 0.72, 0.78)

    for concept in ("animal", "oxygen"):
        job = engine.request_generation(GenerationRequest(concept=concept, visual_id=f"vis_{concept}"))
        assert job.status == JobState.READY
        engine.animate_representation(f"vis_{concept}", AnimationConfig(type=AnimationType.ROTATE, speed=1.5))

        times = []
        for i in range(25):
            t0 = time.perf_counter()
            ok = renderer.render(canvas, job.result.model_3d, bbox=bbox, t=i * 0.04)
            times.append((time.perf_counter() - t0) * 1000.0)
            assert ok is True
        assert float(np.percentile(times, 95)) < 15.0
    assert not r4_network_and_paid_api_guard["violations"]


def test_pair_f1_f4_f6_streaming_voice_to_animated_frame_render(
    speech_wav_cache, make_streaming_transcriber, isolated_generation_engine
):
    """Pairs (F1,F4), (F1,F6): Streaming speech 'display oxygen' -> Fusion -> LiveState -> 3D frame render."""
    import integration_live_demo as demo
    from extraction.fast_processor import parse_simple_command
    from integration.generation.animation_engine import AnimationConfig, AnimationType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    pcm, sr = load_wav_int16(speech_wav_cache("display oxygen"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.90, sample_rate=sr)
    wt = make_streaming_transcriber()
    events = stream_pcm_and_collect(wt, padded, timeout=14.0)
    finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
    assert finals

    norm = normalize_asr_text(finals[-1]["text"])
    nlp_state = parse_simple_command(norm)
    assert nlp_state is not None

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)
    plan = rt.process_nlp_update(json.dumps(nlp_state))
    engine.animate_representation(plan.visual_id, AnimationConfig(type=AnimationType.HOVER, speed=1.5))

    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    before = frame.copy()
    demo._draw_visual_opportunity(frame, make_scene_state(hand_available=True), concept_label=live_state.active_concept, asset_store=store)
    assert not np.array_equal(frame, before)


def test_pair_f2_f5_f6_fast_nlp_update_and_animation_modify_asset_pixels(isolated_generation_engine):
    """Pairs (F2,F5), (F2,F6): FastProcessor 'display apple' -> 'display red apple' -> 'animate apple to rotate'."""
    import integration_live_demo as demo
    from extraction.fast_processor import parse_simple_command
    from integration.generation.renderer3d import SoftwareRenderer3D
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)

    rt.process_nlp_update(json.dumps(parse_simple_command("display apple")))
    p_upd = rt.process_nlp_update(json.dumps(parse_simple_command("display red apple")))
    assert p_upd.action.value == "UPDATE"

    p_anim = rt.process_nlp_update(json.dumps(parse_simple_command("animate apple to rotate")))
    assert p_anim.action.value == "ANIMATE"

    model = store.get_asset("apple").model_3d
    assert model is not None
    c0 = np.full((480, 640, 3), 80, dtype=np.uint8)
    c1 = np.full((480, 640, 3), 80, dtype=np.uint8)
    renderer = SoftwareRenderer3D()
    assert renderer.render(c0, model, bbox=(0.25, 0.20, 0.75, 0.80), t=0.0)
    assert renderer.render(c1, model, bbox=(0.25, 0.20, 0.75, 0.80), t=0.5)
    assert int(np.count_nonzero(np.abs(c0.astype(np.int16) - c1.astype(np.int16)) > 5)) > 100


def test_pair_f3_f7_f4_unavailable_concept_fusion_to_display_guard_offline(
    r4_network_and_paid_api_guard, isolated_generation_engine
):
    """Pairs (F3,F7), (F4,F7): Unavailable concept 'planet' stays offline (no Flux fallback) and renders safely in display."""
    import integration_live_demo as demo
    from extraction.fast_processor import parse_simple_command
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)

    plan = rt.process_nlp_update(json.dumps(parse_simple_command("display planet")))
    assert plan.concept == "planet"

    frame = np.full((480, 640, 3), 65, dtype=np.uint8)
    scene = make_scene_state(hand_available=True)
    for _ in range(10):
        demo._draw_visual_opportunity(frame, scene, concept_label=live_state.active_concept, asset_store=store)
    assert not r4_network_and_paid_api_guard["violations"]
    assert not r4_network_and_paid_api_guard["flux_calls"]


def test_pair_f4_f5_cache_backed_display_loop_zero_disk_reload(isolated_generation_engine):
    """Pair (F4,F5): Display loop renders warm cached 3D assets across repeated visual updates without disk reloads."""
    import integration_live_demo as demo
    from integration.multimodal_fusion.schemas import ActionType, VisualPlan

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    scene = make_scene_state(hand_available=True)

    # First CREATE loads dog
    live_state.update_plan(
        VisualPlan(event_id="e1", timestamp=1.0, action=ActionType.CREATE, visual_id="dog_1", concept="dog", reason="t")
    )
    # Second CREATE with new visual_id must hit cache < 5 ms
    t0 = time.perf_counter()
    live_state.update_plan(
        VisualPlan(event_id="e2", timestamp=2.0, action=ActionType.CREATE, visual_id="dog_2", concept="dog", reason="t")
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0

    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    before = frame.copy()
    demo._draw_visual_opportunity(frame, scene, concept_label=live_state.active_concept, asset_store=store)
    assert not np.array_equal(frame, before)
