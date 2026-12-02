"""
Tier 1 — Core Feature Coverage (F1–F7, >= 5 tests per feature, >= 35 tests).

Opaque-box, requirement-driven verification against ORIGINAL_REQUEST.md (R1–R5)
and PROJECT.md § Interface Contracts.
"""
from __future__ import annotations

import json
import queue
import sys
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
    is_ollama_available,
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
# F1 — R1 Speech / ASR Onset & Decoding Accuracy
# ===========================================================================

def test_f1_transcribe_display_animal_beam5(speech_wav_cache, shared_whisper_model):
    """F1: WhisperTranscriber.transcribe(..., beam_size=5) must decode 'display animal' without onset clipping."""
    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
    text, latency = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    norm = normalize_asr_text(text)
    assert "display" in norm, f"Onset 'display' lost/misrecognized: {text!r}"
    assert "animal" in norm, f"Target 'animal' missing: {text!r}"
    assert "we have" not in norm
    assert latency >= 0.0


def test_f1_transcribe_display_oxygen_and_dna_beam5(speech_wav_cache, shared_whisper_model):
    """F1: WhisperTranscriber.transcribe(..., beam_size=5) accurately decodes scientific commands."""
    for phrase, expected_tokens in (
        ("display oxygen", ("display", "oxygen")),
        ("display DNA on my hand", ("display", "dna", "hand")),
    ):
        pcm, sr = load_wav_int16(speech_wav_cache(phrase))
        padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
        text, _ = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
        norm = normalize_asr_text(text)
        for tok in expected_tokens:
            assert tok in norm, f"Expected token {tok!r} in decoded {text!r} for {phrase!r}"


def test_f1_transcribe_make_it_rotate_and_remove_animal_beam5(speech_wav_cache, shared_whisper_model):
    """F1: WhisperTranscriber.transcribe(..., beam_size=5) decodes follow-up and removal commands."""
    for phrase, expected_tokens in (
        ("make it rotate", ("make", "it", "rotate")),
        ("remove animal", ("remove", "animal")),
    ):
        pcm, sr = load_wav_int16(speech_wav_cache(phrase))
        padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
        text, _ = shared_whisper_model.transcribe(pcm_int16_to_float32(padded), beam_size=5)
        norm = normalize_asr_text(text)
        for tok in expected_tokens:
            assert tok in norm, f"Expected token {tok!r} in decoded {text!r} for {phrase!r}"


def test_f1_streaming_display_animal_preserves_onset_and_finalizes(
    speech_wav_cache, make_streaming_transcriber
):
    """
    F1 (R1 core bug): Streaming _transcribe_loop with 0.55s leading silence must preserve
    'display' (never clipping to 'we have') and emit a finalized transcript event.
    """
    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.90, sample_rate=sr)
    wt = make_streaming_transcriber()
    events = stream_pcm_and_collect(wt, padded, timeout=14.0)

    finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
    assert finals, f"Expected finalized transcript event, got events={events!r}"
    final_norm = normalize_asr_text(finals[-1]["text"])
    assert "display" in final_norm, f"Streaming clipped onset in {finals[-1]!r}"
    assert "animal" in final_norm, f"Streaming missed target in {finals[-1]!r}"
    assert "we have" not in final_norm


def test_f1_streaming_display_dna_on_my_hand_and_oxygen_finalizes(
    speech_wav_cache, make_streaming_transcriber
):
    """F1: Streaming ASR preserves onset and emits final transcripts for 'display oxygen' and 'display DNA on my hand'."""
    for phrase, expected_tokens in (
        ("display oxygen", ("display", "oxygen")),
        ("display DNA on my hand", ("display", "dna", "hand")),
    ):
        pcm, sr = load_wav_int16(speech_wav_cache(phrase))
        padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.90, sample_rate=sr)
        wt = make_streaming_transcriber()
        events = stream_pcm_and_collect(wt, padded, timeout=15.0)
        finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
        assert finals, f"No final event for {phrase!r}: events={events!r}"
        final_norm = normalize_asr_text(finals[-1]["text"])
        for tok in expected_tokens:
            assert tok in final_norm, f"Expected {tok!r} in final {finals[-1]!r} for {phrase!r}"


def test_f1_streaming_make_it_rotate_and_remove_animal_finalizes(
    speech_wav_cache, make_streaming_transcriber
):
    """F1: Streaming ASR finalizes 'make it rotate' and 'remove animal' cleanly."""
    for phrase, expected_tokens in (
        ("make it rotate", ("make", "rotate")),
        ("remove animal", ("remove", "animal")),
    ):
        pcm, sr = load_wav_int16(speech_wav_cache(phrase))
        padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.90, sample_rate=sr)
        wt = make_streaming_transcriber()
        events = stream_pcm_and_collect(wt, padded, timeout=14.0)
        finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
        assert finals, f"No final event for {phrase!r}: events={events!r}"
        final_norm = normalize_asr_text(finals[-1]["text"])
        for tok in expected_tokens:
            assert tok in final_norm, f"Expected {tok!r} in final {finals[-1]!r} for {phrase!r}"


# ===========================================================================
# F2 — R1/R3 Deterministic FastProcessor & Local QwenExtractor
# ===========================================================================

def test_f2_fast_processor_display_animal_and_oxygen_sub_5ms():
    """F2: FastProcessor.parse_simple_command parses 'display animal' and 'display oxygen' in < 5 ms."""
    from extraction.fast_processor import parse_simple_command

    for phrase, expected_concept in (("display animal", "animal"), ("display oxygen", "oxygen")):
        t0 = time.perf_counter()
        state = parse_simple_command(phrase)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert state is not None, f"FastProcessor returned None for {phrase!r}"
        assert elapsed_ms < 5.0, f"FastProcessor took {elapsed_ms:.3f} ms (>= 5 ms)"
        validate_nlp_state_schema(state)
        assert state["semantic_graph"]["entities"][0]["name"] == expected_concept
        assert state["speaker_activity"][0]["intent"] == "demonstrating"


def test_f2_fast_processor_display_dna_on_my_hand_sub_5ms():
    """F2: FastProcessor parses 'display DNA on my hand' with object 'dna' and spatial anchor 'hand' in < 5 ms."""
    from extraction.fast_processor import parse_simple_command

    t0 = time.perf_counter()
    state = parse_simple_command("display DNA on my hand")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert state is not None
    assert elapsed_ms < 5.0
    validate_nlp_state_schema(state)
    entities = state["semantic_graph"]["entities"]
    assert entities[0]["name"] == "dna"
    assert entities[0]["class"] == "object"
    rels = state["semantic_graph"]["relationships"]
    assert any(r["predicate"] == "anchored_on" and r["object"] == "hand" for r in rels)


def test_f2_fast_processor_remove_animal_sub_5ms():
    """F2: FastProcessor parses 'remove animal' with instructing intent in < 5 ms."""
    from extraction.fast_processor import parse_simple_command

    t0 = time.perf_counter()
    state = parse_simple_command("remove animal")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert state is not None
    assert elapsed_ms < 5.0
    validate_nlp_state_schema(state)
    assert state["speaker_activity"][0]["intent"] == "instructing"
    assert state["semantic_graph"]["entities"][0]["name"] == "animal"


def test_f2_fast_processor_queue_routing_fast_vs_qwen():
    """F2: FastProcessor.start_processing emits deterministic commands directly to ui_queue and routes stateless coreference."""
    from extraction.fast_processor import FastProcessor

    text_q: queue.Queue = queue.Queue()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()

    fp = FastProcessor()
    fp.start_processing(text_q, nlp_q, ui_q)
    try:
        # 1. Stateless pronoun without prior context goes to nlp_queue (or requires context)
        text_q.put({"text": "make it rotate", "is_partial": False, "correlation_id": "c0"})
        deadline = time.monotonic() + 2.0
        saw_c0 = False
        while time.monotonic() < deadline and not saw_c0:
            try:
                item = nlp_q.get(timeout=0.1)
                if item.get("correlation_id") == "c0":
                    saw_c0 = True
            except queue.Empty:
                pass
        assert saw_c0, "Stateless 'make it rotate' without context must route to nlp_queue"

        # Drain transcript_update emitted for c0
        while not ui_q.empty():
            ui_q.get_nowait()

        # 2. Direct literal command resolves immediately via deterministic parser on ui_queue
        text_q.put({"text": "display animal", "is_partial": False, "correlation_id": "c1"})
        nlp_updates = []
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                ev = ui_q.get(timeout=0.1)
                if ev.get("type") == "nlp_update" and ev.get("correlation_id") == "c1":
                    nlp_updates.append(ev)
                    break
            except queue.Empty:
                pass
        assert nlp_updates, "Deterministic 'display animal' did not produce nlp_update on ui_queue"
        assert nlp_updates[0].get("parser") == "deterministic"
        assert nlp_updates[0]["state"]["semantic_graph"]["entities"][0]["name"] == "animal"
        assert nlp_q.empty(), "Deterministic command should not be queued to slow Ollama nlp_queue"
    finally:
        fp.stop_processing()


def test_f2_qwen_extractor_local_ollama_schema_conformance(isolated_nlp_outputs):
    """F2: Local Ollama QwenExtractor produces schema-valid JSON and resolves coreference when daemon is reachable."""
    if not is_ollama_available("qwen2.5:3b"):
        pytest.skip("Local Ollama daemon / qwen2.5:3b not reachable")

    from extraction.fast_processor import parse_simple_command
    from extraction.qwen_extractor import QwenExtractor

    ctx_state = parse_simple_command("display animal")
    extractor = QwenExtractor()
    state, latency = extractor.extract("make it rotate", json.dumps(ctx_state), is_partial=False)

    assert state, "QwenExtractor returned empty state"
    assert latency > 0.0
    validate_nlp_state_schema(state)
    corefs = state.get("coreference_resolutions", [])
    resolved_targets = [c.get("resolved_entity", "").lower() for c in corefs]
    entity_names = [e.get("name", "").lower() for e in state["semantic_graph"]["entities"]]
    assert any("animal" in t for t in resolved_targets + entity_names), (
        f"Expected coreference/entity 'animal' in Qwen output: {state!r}"
    )


def test_f2_qwen_extractor_deterministic_offline_fallback_and_isolated_save(
    isolated_nlp_outputs, monkeypatch
):
    """F2: When Ollama is unreachable, QwenExtractor degrades cleanly without crashing and writes only to isolated dirs."""
    import ollama
    from extraction.qwen_extractor import QwenExtractor

    rt_dir, sb_dir = isolated_nlp_outputs
    monkeypatch.setattr(ollama, "chat", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))

    extractor = QwenExtractor()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    extractor.start_processing(nlp_q, ui_q)
    try:
        nlp_q.put({"text": "display a dog on my hand", "correlation_id": "offline_1", "enqueued_ns": time.perf_counter_ns()})
        deadline = time.monotonic() + 3.0
        out = None
        while time.monotonic() < deadline:
            try:
                out = ui_q.get(timeout=0.1)
                break
            except queue.Empty:
                pass
        assert out is not None, "Expected fallback nlp_update when Ollama is unreachable"
        assert out["type"] == "nlp_update"
        validate_nlp_state_schema(out["state"])
        assert (rt_dir / "nlp_state_latest.json").is_file()
        assert (sb_dir / "nlp_state_latest.json").is_file()
    finally:
        extractor.stop_processing()


# ===========================================================================
# F3 — R1/R3 MultimodalRuntime & VisualPlanner
# ===========================================================================

def test_f3_runtime_create_action_from_fast_nlp():
    """F3: MultimodalRuntime emits ActionType.CREATE for 'display animal'."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    nlp_json = make_nlp_json(
        "display animal",
        intent="demonstrating",
        entities=[{"id": "animal", "name": "animal", "class": "object", "status": "new_explicit"}],
    )
    plan = rt.process_nlp_update(nlp_json)
    assert plan is not None
    assert plan.action == ActionType.CREATE
    assert plan.concept == "animal"
    assert plan.visual_id == "animal"


def test_f3_runtime_update_action_color_and_properties():
    """F3: MultimodalRuntime emits ActionType.UPDATE preserving visual_id and color property."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    p1 = rt.process_nlp_update(
        make_nlp_json("display apple", entities=[{"id": "apple", "name": "apple", "class": "object", "status": "new_explicit"}])
    )
    assert p1.action == ActionType.CREATE

    p2 = rt.process_nlp_update(
        make_nlp_json(
            "change apple color to red",
            intent="instructing",
            entities=[{"id": "apple", "name": "apple", "class": "object", "status": "new_explicit"}],
            rels=[{"subject": "apple", "predicate": "color", "object": "red", "type": "property"}],
        )
    )
    assert p2.action == ActionType.UPDATE
    assert p2.visual_id == p1.visual_id
    assert "color:red" in p2.semantic_state.properties


def test_f3_runtime_move_action_with_vision_anchor():
    """F3: MultimodalRuntime emits ActionType.MOVE with spatial anchor when Vision anchor is available."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    rt.process_nlp_update(
        make_nlp_json("display dog", entities=[{"id": "dog_1", "name": "dog", "class": "object", "status": "new_explicit"}])
    )
    rt.process_vision_update(make_scene_state(table_available=True))
    p_move = rt.process_nlp_update(
        make_nlp_json(
            "move it onto the table",
            intent="instructing",
            corefs=[{"text_reference": "it", "resolved_entity": "dog_1"}],
        )
    )
    assert p_move.action == ActionType.MOVE
    assert p_move.visual_id == "dog_1"
    assert p_move.spatial is not None and p_move.spatial.anchored is True


def test_f3_runtime_animate_action_with_coreference():
    """F3: MultimodalRuntime emits ActionType.ANIMATE for 'make it rotate' after creating DNA."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    rt.process_nlp_update(
        make_nlp_json("display DNA", entities=[{"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"}])
    )
    p_anim = rt.process_nlp_update(
        make_nlp_json(
            "make it rotate",
            intent="instructing",
            corefs=[{"text_reference": "it", "resolved_entity": "dna"}],
        )
    )
    assert p_anim.action == ActionType.ANIMATE
    assert p_anim.visual_id == "dna"
    assert p_anim.animation is not None
    assert p_anim.animation.type == "rotate"


def test_f3_runtime_remove_action_clears_visual():
    """F3: MultimodalRuntime emits ActionType.REMOVE and removes visual from active state."""
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    rt.process_nlp_update(
        make_nlp_json("display animal", entities=[{"id": "animal", "name": "animal", "class": "object", "status": "new_explicit"}])
    )
    p_rem = rt.process_nlp_update(
        make_nlp_json(
            "remove animal",
            intent="instructing",
            entities=[{"id": "animal", "name": "animal", "class": "object", "status": "new_explicit"}],
        )
    )
    assert p_rem.action == ActionType.REMOVE
    assert p_rem.visual_id == "animal"

    # Recreating afterward must emit CREATE, not UPDATE
    p_re = rt.process_nlp_update(
        make_nlp_json("display animal", entities=[{"id": "animal", "name": "animal", "class": "object", "status": "new_explicit"}])
    )
    assert p_re.action == ActionType.CREATE


def test_f3_visual_planner_selects_non_anchor_object_over_hand_and_head():
    """
    F3 (PROJECT.md § Interface Contracts): VisualPlanner.plan MUST select the non-anchor
    object ('DNA', 'oxygen') even when a spatial_anchor ('hand', 'head') appears first.
    """
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    for anchor_id, anchor_name, obj_id, obj_name, text in (
        ("hand", "hand", "dna", "DNA", "display DNA on my hand"),
        ("head", "head", "oxygen", "oxygen", "show oxygen above my head"),
    ):
        rt = MultimodalRuntime()
        nlp_json = make_nlp_json(
            text,
            intent="demonstrating",
            entities=[
                {"id": anchor_id, "name": anchor_name, "class": "spatial_anchor", "status": "new_explicit"},
                {"id": obj_id, "name": obj_name, "class": "object", "status": "new_explicit"},
            ],
            rels=[{"subject": obj_id, "predicate": "anchored_on", "object": anchor_id, "type": "spatial"}],
        )
        plan = rt.process_nlp_update(nlp_json)
        assert plan.action == ActionType.CREATE
        assert plan.concept.lower() == obj_name.lower(), (
            f"VisualPlanner selected anchor {plan.concept!r} instead of {obj_name!r}"
        )
        assert plan.visual_id == obj_id


# ===========================================================================
# F4 — R2 Window & Display Loop Stability
# ===========================================================================

def test_f4_draw_visual_opportunity_with_active_3d_models(isolated_generation_engine):
    """F4 (R2 _C_BORDER fix): _draw_visual_opportunity renders active 3D models without NameError."""
    import integration_live_demo as demo
    from integration.generation import GenerationRequest

    engine, store = isolated_generation_engine
    scene = make_scene_state(hand_available=True)

    for concept in ("oxygen", "DNA", "dog", "apple"):
        job = engine.request_generation(GenerationRequest(concept=concept, visual_id=f"vis_{concept}"))
        assert job.status.value == "ready", f"Failed to prepare {concept}: {job.error}"

        frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
        before = frame.copy()
        demo._draw_visual_opportunity(frame, scene, concept_label=concept, asset_store=store)
        assert not np.array_equal(frame, before), f"No pixels drawn for 3D concept {concept!r}"


def test_f4_draw_integration_hud_all_states():
    """F4: _draw_integration_hud renders cleanly with None plan and all ActionType states."""
    import integration_live_demo as demo
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    rt = MultimodalRuntime()
    p_create = rt.process_nlp_update(
        make_nlp_json("display DNA", entities=[{"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"}])
    )
    p_anim = rt.process_nlp_update(
        make_nlp_json("make it rotate", intent="instructing", corefs=[{"text_reference": "it", "resolved_entity": "dna"}])
    )
    p_rem = rt.process_nlp_update(
        make_nlp_json("remove DNA", intent="instructing", entities=[{"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"}])
    )
    p_none = rt.process_nlp_update(make_nlp_json("hello", intent="casual"))

    for plan in (None, p_create, p_anim, p_rem, p_none):
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        before = frame.copy()
        demo._draw_integration_hud(
            frame,
            transcript="display DNA",
            is_partial=False,
            intent="demonstrating",
            intent_conf=0.95,
            entities=[{"name": "DNA", "class": "object", "status": "new_explicit"}],
            plan=plan,
        )
        assert not np.array_equal(frame, before)


def test_f4_live_state_update_plan_all_actions(isolated_generation_engine):
    """F4: LiveState.update_plan handles CREATE, UPDATE, MOVE, ANIMATE (all types), REMOVE, NONE without TypeError/ValueError."""
    import integration_live_demo as demo
    from integration.multimodal_fusion.schemas import (
        ActionType,
        AnchorType,
        AnimationInfo,
        ConfidenceScore,
        Representation,
        RepresentationType,
        SemanticState,
        SpatialInfo,
        VisualPlan,
    )

    engine, _ = isolated_generation_engine
    state = demo.LiveState(generation_engine=engine)

    def _plan(action, visual_id="dna", concept="DNA", anim=None, props=None):
        return VisualPlan(
            event_id=f"ev_{action.value}",
            timestamp=time.time(),
            action=action,
            visual_id=visual_id,
            concept=concept,
            representation=Representation(type=RepresentationType.TYPE_3D, description=concept),
            semantic_state=SemanticState(properties=props or []),
            spatial=SpatialInfo(anchored=True, anchor_type=AnchorType.HAND, position=[0.5, 0.5, 0.0], scale=1.1),
            animation=anim,
            reason="test",
            confidence=ConfidenceScore(overall=0.9, semantic=0.9, reference=0.9, spatial=0.9, opportunity=0.9),
        )

    state.update_plan(_plan(ActionType.CREATE))
    assert state.active_concept == "DNA"
    state.update_plan(_plan(ActionType.UPDATE, props=["color:red"]))
    state.update_plan(_plan(ActionType.MOVE))
    for anim_name in ("rotate", "spin", "bounce", "hover", "pause", "resume", "stop"):
        state.update_plan(_plan(ActionType.ANIMATE, anim=AnimationInfo(type=anim_name, state=anim_name, speed=1.5)))
    state.update_plan(_plan(ActionType.NONE))
    state.update_plan(_plan(ActionType.REMOVE))
    assert state.active_concept is None


def test_f4_live_state_animate_preserves_active_concept_and_registers_animation(isolated_generation_engine):
    """F4: LiveState ANIMATE keeps active_concept rendered and binds active track in AnimationEngine."""
    import integration_live_demo as demo
    from integration.multimodal_fusion.schemas import ActionType, AnimationInfo, VisualPlan

    engine, _ = isolated_generation_engine
    state = demo.LiveState(generation_engine=engine)
    state.update_plan(
        VisualPlan(event_id="e1", timestamp=1.0, action=ActionType.CREATE, visual_id="dna", concept="DNA", reason="test")
    )
    state.update_plan(
        VisualPlan(
            event_id="e2",
            timestamp=2.0,
            action=ActionType.ANIMATE,
            visual_id="dna",
            concept="DNA",
            animation=AnimationInfo(type="rotate", state="rotate", speed=2.0),
            reason="test",
        )
    )
    assert state.active_concept == "DNA"
    assert "dna" in engine.instant_engine.animation_engine._active_tracks


def test_f4_timed_live_demo_run_exits_zero_cleanly(isolated_live_demo_env, monkeypatch):
    """F4: Real integration_live_demo.run(timeout=0.9, show_hud=True) with synthetic frames exits 0 cleanly."""
    demo = isolated_live_demo_env["demo"]
    trace_path = isolated_live_demo_env["trace_path"]

    monkeypatch.setattr(demo, "Camera", lambda *a, **k: SyntheticCamera(frame_delay_sec=0.01))
    monkeypatch.setattr(demo, "SceneBuilder", lambda *a, **k: StubSceneBuilder())
    monkeypatch.setattr(
        demo,
        "_nlp_thread",
        lambda mic_device, model_name, runtime, live_state, stop_event, trace: stop_event.wait(0.8),
    )

    rc = demo.run(timeout=0.9, show_hud=True)
    assert rc == 0
    assert trace_path.is_file() and trace_path.stat().st_size > 0


# ===========================================================================
# F5 — R3 Asset Resolution & Cache Latency
# ===========================================================================

def test_f5_generation_engine_resolves_animal_concept(isolated_generation_engine):
    """F5 (R3 'animal' fix): GenerationEngine must resolve 'animal' to a valid 3D animal asset."""
    from integration.generation import GenerationRequest, JobState

    engine, store = isolated_generation_engine
    job = engine.request_generation(GenerationRequest(concept="animal", visual_id="vis_animal"))
    assert job.status == JobState.READY, f"'animal' failed to resolve: {job.error}"
    assert job.result is not None and job.result.model_3d is not None
    assert job.result.model_3d.total_triangles() > 0
    assert store.has_valid_asset("animal")


def test_f5_generation_engine_resolves_required_scientific_and_everyday_concepts(isolated_generation_engine):
    """F5: GenerationEngine resolves DNA, oxygen, apple, dog, and water molecule to valid 3D models."""
    from integration.generation import GenerationRequest, JobState

    engine, store = isolated_generation_engine
    for concept in ("DNA", "oxygen", "apple", "dog", "water molecule"):
        job = engine.request_generation(GenerationRequest(concept=concept, visual_id=f"vis_{concept}"))
        assert job.status == JobState.READY, f"{concept!r} failed: {job.error}"
        assert job.result.model_3d is not None
        assert job.result.model_3d.total_triangles() > 0
        assert store.has_valid_asset(concept)


def test_f5_instant_engine_warm_cache_hit_active_and_fresh_visual_id(isolated_generation_engine):
    """F5: Warm cache check precedes disk GLB loading — repeat hits (< 5 ms) work for same AND fresh visual_id."""
    engine, _ = isolated_generation_engine
    ie = engine.instant_engine

    # Cold load
    m1, _ = ie.get_or_create_representation("dog", visual_id="vis_dog_1")
    assert m1 is not None

    # Same visual_id hit
    m2, lat_same = ie.get_or_create_representation("dog", visual_id="vis_dog_1")
    assert m2 is not None and lat_same < 5.0, f"Same visual_id cache hit slow: {lat_same:.2f} ms"

    # Fresh visual_id cache hit (must NOT re-read GLB from disk)
    m3, lat_fresh = ie.get_or_create_representation("dog", visual_id="vis_dog_fresh_2")
    assert m3 is not None and lat_fresh < 5.0, f"Fresh visual_id cache hit missed _cache: {lat_fresh:.2f} ms"


def test_f5_catalogue_db_resolution_finds_indexed_assets(isolated_generation_engine):
    """F5: GenerationEngine wired with assets/catalogue.db resolves indexed CC0 concepts."""
    from integration.generation import GenerationRequest, JobState

    assert CATALOGUE_DB.is_file()
    engine, _ = isolated_generation_engine
    for concept in ("heart", "jupiter", "volcano"):
        job = engine.request_generation(GenerationRequest(concept=concept, visual_id=f"vis_{concept}"))
        assert job.status == JobState.READY, f"Catalogue asset {concept!r} failed: {job.error}"
        assert job.result.model_3d is not None


def test_f5_asset_store_sync_on_create_update_remove(isolated_generation_engine):
    """F5: ConceptAssetStore tracks CREATE, increments version on UPDATE, and clears on REMOVE."""
    from integration.generation import GenerationRequest, JobState

    engine, store = isolated_generation_engine
    job = engine.request_generation(GenerationRequest(concept="apple", visual_id="vis_apple"))
    assert job.status == JobState.READY
    assert store.has_valid_asset("apple")
    v1 = store.get_asset("apple").version

    updated = engine.update_representation("vis_apple", {"scale": 1.4})
    assert updated is not None
    assert store.get_asset("apple").version > v1

    engine.remove_representation("vis_apple")
    assert not store.has_valid_asset("apple")


# ===========================================================================
# F6 — R3 Animation Execution & Overlay Rendering Quality / Latency
# ===========================================================================

def test_f6_animation_types_and_config_type_alias_contract():
    """F6 (PROJECT.md § Interface Contracts): AnimationType & AnimationConfig accept all required types and kwargs."""
    from integration.generation.animation_engine import AnimationConfig, AnimationType

    expected = {
        "rotate", "spin", "orbit", "bounce", "pulse", "oscillate",
        "hover", "fall", "swing", "shake", "flip", "scale", "move", "stop", "none",
    }
    actual = {m.value for m in AnimationType}
    missing = expected - actual
    assert not missing, f"AnimationType missing values: {sorted(missing)}"

    cfg = AnimationConfig(
        type=AnimationType.ROTATE,
        speed=1.5,
        direction=-1.0,
        intensity=0.8,
        transition_seconds=0.3,
        axis=(0.0, 1.0, 0.0),
        distance=0.6,
        loop=True,
        target_node="root",
        pivot_node="center",
    )
    assert cfg.animation_type == AnimationType.ROTATE


def test_f6_animation_engine_produces_time_varying_model3d_transforms():
    """F6: AnimationEngine drives real time-varying Model3D transforms across ROTATE, BOUNCE, HOVER, SPIN, FALL."""
    from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
    from integration.generation.model3d import load_glb

    for anim_type in (
        AnimationType.ROTATE,
        AnimationType.BOUNCE,
        AnimationType.HOVER,
        AnimationType.SPIN,
        AnimationType.FALL,
    ):
        model = load_glb(MODELS_DIR / "animals" / "dog.glb")
        ae = AnimationEngine()
        ae.register("vis_dog", model)
        ae.start("vis_dog", AnimationConfig(type=anim_type, speed=2.0, intensity=1.0))

        mats_t0 = [mat.copy() for _, mat in model.get_all_meshes_with_transforms(t=0.0)]
        mats_t1 = [mat.copy() for _, mat in model.get_all_meshes_with_transforms(t=0.5)]
        assert any(not np.allclose(a, b, atol=1e-4) for a, b in zip(mats_t0, mats_t1)), (
            f"AnimationType.{anim_type.name} produced zero Model3D transform delta between t=0.0 and t=0.5"
        )


def test_f6_animation_pixel_delta_inside_bbox_preserves_outside_background():
    """F6: Animated Model3D renders distinct pixels inside bbox across t while preserving outside pixels."""
    from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
    from integration.generation.model3d import load_glb
    from integration.generation.renderer3d import SoftwareRenderer3D

    model = load_glb(MODELS_DIR / "animals" / "dog.glb")
    ae = AnimationEngine()
    ae.register("vis_dog", model)
    ae.start("vis_dog", AnimationConfig(type=AnimationType.ROTATE, speed=2.0))

    renderer = SoftwareRenderer3D()
    bbox = (0.25, 0.20, 0.75, 0.80)
    c0 = np.full((480, 640, 3), 110, dtype=np.uint8)
    c1 = np.full((480, 640, 3), 110, dtype=np.uint8)

    assert renderer.render(c0, model, bbox=bbox, t=0.0)
    assert renderer.render(c1, model, bbox=bbox, t=0.6)

    y1, y2 = int(480 * bbox[1]), int(480 * bbox[3])
    x1, x2 = int(640 * bbox[0]), int(640 * bbox[2])
    diff_inside = np.abs(c0[y1:y2, x1:x2].astype(np.int16) - c1[y1:y2, x1:x2].astype(np.int16))
    assert int(np.count_nonzero(diff_inside > 5)) > 100

    # Corners outside bbox untouched
    assert np.all(c0[:50, :50] == 110)
    assert np.all(c1[430:, 590:] == 110)


def test_f6_overlay_visual_quality_and_soft_shadow():
    """F6: SoftwareRenderer3D produces vibrant non-muddy overlays, highlights >= 180, and soft contact shadow."""
    from integration.generation.model3d import load_glb
    from integration.generation.renderer3d import SoftwareRenderer3D

    renderer = SoftwareRenderer3D()
    model = load_glb(MODELS_DIR / "chemistry" / "oxygen_atom.glb")

    dark_bg = np.zeros((480, 640, 3), dtype=np.uint8)
    assert renderer.render(dark_bg, model, bbox=(0.2, 0.2, 0.8, 0.8), t=0.8)
    fg = dark_bg[dark_bg > 0]
    assert len(fg) > 1000
    assert float(fg.mean()) >= 55.0
    assert int(fg.max()) >= 180

    gray_bg = np.full((480, 640, 3), 150, dtype=np.uint8)
    assert renderer.render(gray_bg, model, bbox=(0.2, 0.2, 0.8, 0.8), t=0.0)
    shadow_zone = gray_bg[int(480 * 0.74) : int(480 * 0.83), int(640 * 0.30) : int(640 * 0.70)]
    assert int(shadow_zone.min()) >= 40


def test_f6_render_box_and_asset_bgra_alpha_compositing():
    """F6: render_box_and_asset composites BGRA 2D assets using alpha channel without overwriting transparent pixels."""
    from MagicMirror_Visualisation.src.perception.assets import ConceptAsset, render_box_and_asset

    bgra = np.zeros((100, 100, 4), dtype=np.uint8)
    bgra[25:75, 25:75] = (20, 220, 40, 255)  # opaque green square inside transparent border
    asset = ConceptAsset(concept="badge", image=bgra, status="ready")

    frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    render_box_and_asset(frame, bbox=(0.25, 0.25, 0.75, 0.75), concept_label="badge", asset=asset)

    # Center of box should show green foreground
    center_px = frame[150, 200]
    assert int(center_px[1]) > 180 and int(center_px[0]) < 60
    # Interior corner (transparent in BGRA) should retain 120 background
    transparent_px = frame[90, 115]
    assert np.all(transparent_px == 120)


def test_f6_software_renderer_3d_p95_under_15ms_at_720p():
    """F6 (PROJECT.md § Interface Contracts): SoftwareRenderer3D.render p95 < 15 ms at 1280x720."""
    from integration.generation.model3d import load_glb
    from integration.generation.renderer3d import SoftwareRenderer3D

    renderer = SoftwareRenderer3D()
    canvas = np.full((720, 1280, 3), 90, dtype=np.uint8)
    bbox = (0.28, 0.18, 0.72, 0.78)

    for rel_path in (
        "animals/dog.glb",
        "biology/dna_double_helix.glb",
        "chemistry/oxygen_atom.glb",
    ):
        model = load_glb(MODELS_DIR / rel_path)
        for w in range(3):
            renderer.render(canvas, model, bbox=bbox, t=w * 0.05)

        times_ms = []
        for i in range(40):
            t0 = time.perf_counter()
            ok = renderer.render(canvas, model, bbox=bbox, t=i * 0.033)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert ok is True

        p95 = float(np.percentile(times_ms, 95))
        assert p95 < 15.0, f"{rel_path} 720p render p95={p95:.2f} ms exceeds 15.0 ms target"


# ===========================================================================
# F7 — R4 Zero Paid APIs / Local-Only Compliance
# ===========================================================================

def test_f7_flux_cloud_provider_unavailable_with_scrubbed_env(r4_network_and_paid_api_guard):
    """F7: FluxCloudProvider.is_available() is False when paid API env vars are scrubbed."""
    from integration.generation.providers.flux_cloud import FluxCloudProvider

    provider = FluxCloudProvider(asset_dir=REPO_ROOT / "assets")
    assert provider.is_available() is False


def test_f7_google_genai_unimported_and_blocked_across_runtime(r4_network_and_paid_api_guard):
    """F7: Runtime imports succeed with google.genai blocked and never load gemini_extractor."""
    import integration_live_demo  # noqa: F401
    from asr.whisper_transcriber import WhisperTranscriber  # noqa: F401
    from extraction.fast_processor import FastProcessor  # noqa: F401
    from extraction.qwen_extractor import QwenExtractor  # noqa: F401
    from integration.generation import GenerationEngine  # noqa: F401
    from integration.runtime.multimodal_runtime import MultimodalRuntime  # noqa: F401

    assert sys.modules.get("google.genai") is None
    assert not any("gemini_extractor" in name for name in sys.modules)


def test_f7_zero_external_network_calls_during_nlp_fusion_generation_render(
    r4_network_and_paid_api_guard, isolated_generation_engine
):
    """F7: FastProcessor + MultimodalRuntime + GenerationEngine + SoftwareRenderer3D perform zero non-loopback calls."""
    from extraction.fast_processor import parse_simple_command
    from integration.generation import GenerationRequest, JobState
    from integration.generation.renderer3d import SoftwareRenderer3D
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, _ = isolated_generation_engine
    rt = MultimodalRuntime()
    nlp_state = parse_simple_command("display oxygen")
    plan = rt.process_nlp_update(json.dumps(nlp_state))
    job = engine.request_generation(GenerationRequest(concept=plan.concept, visual_id=plan.visual_id))
    assert job.status == JobState.READY

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    assert SoftwareRenderer3D().render(canvas, job.result.model_3d, bbox=(0.2, 0.2, 0.8, 0.8), t=0.2)
    assert not r4_network_and_paid_api_guard["violations"]
    assert not r4_network_and_paid_api_guard["flux_calls"]


def test_f7_generation_engine_2d_fallback_uses_local_procedural_not_flux(
    r4_network_and_paid_api_guard, isolated_generation_engine
):
    """F7: Secondary 2D generation falls back to local procedural provider without invoking FluxCloudProvider."""
    from integration.generation import GenerationMode, GenerationRequest, JobState

    engine, _ = isolated_generation_engine
    job = engine.request_generation(
        GenerationRequest(
            concept="custom diagram",
            visual_id="vis_diag",
            prefer_3d=False,
            mode=GenerationMode.TEXT_TO_IMAGE,
        )
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = engine.get_job_status("custom diagram")
        if cur and cur.status in (JobState.READY, JobState.FAILED):
            job = cur
            break
        time.sleep(0.05)

    assert job.status == JobState.READY
    assert job.provider != "flux_cloud"
    assert not r4_network_and_paid_api_guard["flux_calls"]
    assert not r4_network_and_paid_api_guard["violations"]


def test_f7_whisper_transcriber_runs_locally_under_network_guard(
    r4_network_and_paid_api_guard, speech_wav_cache
):
    """F7: WhisperTranscriber instantiates and transcribes offline with zero external network calls."""
    from asr.whisper_transcriber import WhisperTranscriber

    wt = WhisperTranscriber()
    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.75, sample_rate=sr)
    text, _ = wt.transcribe(pcm_int16_to_float32(padded), beam_size=5)
    assert "animal" in normalize_asr_text(text)
    assert not r4_network_and_paid_api_guard["violations"]
