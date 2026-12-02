"""
Tier 4 — Real-World Application E2E Scenarios (S1–S5).

Exercises complete multi-feature user workflows, extended-run soak stability,
quantitative latency SLAs, and strict R4 offline/zero-paid-API enforcement.
"""
from __future__ import annotations

import json
import queue
import threading
import time

import numpy as np

from .conftest import (
    MODELS_DIR,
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
)


def test_s1_voice_display_animal_end_to_end_to_live_frame(
    speech_wav_cache,
    make_streaming_transcriber,
    isolated_generation_engine,
    r4_network_and_paid_api_guard,
):
    """
    Scenario S1: Voice 'display animal' (16 kHz PCM + 0.55s leading silence) ->
    WhisperTranscriber -> FastProcessor -> MultimodalRuntime -> LiveState +
    GenerationEngine -> live 720p frame render under R4 network guard.
    """
    import integration_live_demo as demo
    from extraction.fast_processor import parse_simple_command
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    padded = pad_pcm_silence(pcm, leading_sec=0.55, trailing_sec=0.90, sample_rate=sr)
    wt = make_streaming_transcriber()
    events = stream_pcm_and_collect(wt, padded, timeout=14.0)

    finals = [ev for ev in events if is_final_asr_event(ev) and (ev.get("text") or "").strip()]
    assert finals, f"S1 ASR failed to finalize: {events!r}"
    norm = normalize_asr_text(finals[-1]["text"])
    assert "display" in norm and "animal" in norm, f"S1 ASR misrecognized: {finals[-1]!r}"
    assert "we have" not in norm

    nlp_state = parse_simple_command(norm)
    assert nlp_state is not None

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)

    live_state.update_nlp(nlp_state)
    plan = rt.process_nlp_update(json.dumps(nlp_state))
    assert plan.action == ActionType.CREATE
    assert plan.concept == "animal"
    assert store.has_valid_asset("animal")

    frame = np.full((720, 1280, 3), 85, dtype=np.uint8)
    before = frame.copy()
    t_txt, ip, intent, conf, ents, p_snap, active_concept = live_state.snapshot()
    assert active_concept == "animal"
    demo._draw_visual_opportunity(frame, make_scene_state(hand_available=True), concept_label=active_concept, asset_store=store)
    demo._draw_integration_hud(frame, t_txt, ip, intent, conf, ents, p_snap)
    assert not np.array_equal(frame, before)
    assert not r4_network_and_paid_api_guard["violations"]
    assert not r4_network_and_paid_api_guard["flux_calls"]


def test_s2_spatial_anchor_dna_on_hand_and_make_it_rotate_animation(
    speech_wav_cache,
    shared_whisper_model,
    isolated_generation_engine,
    isolated_nlp_outputs,
    monkeypatch,
):
    """
    Scenario S2: 'display DNA on my hand' -> ASR/NLP -> Fusion (selects 'DNA' over 'hand',
    anchored=True) -> 3D render -> 'make it rotate' -> ANIMATE -> real transform & pixel animation.
    """
    import integration_live_demo as demo
    from extraction.fast_processor import FastProcessor
    from extraction.qwen_extractor import QwenExtractor
    from integration.multimodal_fusion.schemas import ActionType, AnchorType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    # Step 1: Voice "display DNA on my hand"
    pcm1, sr1 = load_wav_int16(speech_wav_cache("display DNA on my hand"))
    t1, _ = shared_whisper_model.transcribe(
        pcm_int16_to_float32(pad_pcm_silence(pcm1, 0.55, 0.75, sr1)), beam_size=5
    )
    norm1 = normalize_asr_text(t1)
    assert "display" in norm1 and "dna" in norm1 and "hand" in norm1

    # Step 2: Voice "make it rotate"
    pcm2, sr2 = load_wav_int16(speech_wav_cache("make it rotate"))
    t2, _ = shared_whisper_model.transcribe(
        pcm_int16_to_float32(pad_pcm_silence(pcm2, 0.55, 0.75, sr2)), beam_size=5
    )
    norm2 = normalize_asr_text(t2)
    assert "rotate" in norm2

    # If Ollama isn't running, provide deterministic local mock for coreference turn
    if not is_ollama_available("qwen2.5:3b"):
        import ollama
        monkeypatch.setattr(
            ollama,
            "chat",
            lambda *a, **k: {
                "message": {
                    "content": json.dumps(
                        {
                            "speaker_activity": [{"intent": "instructing", "confidence": 0.95}],
                            "semantic_graph": {
                                "entities": [{"id": "dna", "name": "dna", "class": "object", "status": "existing"}],
                                "relationships": [{"subject": "dna", "predicate": "animation", "object": "rotate", "type": "action"}],
                                "quantities": [],
                            },
                            "explicit_information": ["rotate dna"],
                            "inferred_information": [],
                            "coreference_resolutions": [{"text_reference": "it", "resolved_entity": "dna"}],
                            "explanation_state": {"current_topic": "dna", "active_concept": "dna", "recent_entities": ["dna"]},
                        }
                    )
                }
            },
        )

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)
    rt.process_vision_update(make_scene_state(hand_available=True))

    text_q: queue.Queue = queue.Queue()
    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    fp = FastProcessor()
    qe = QwenExtractor()
    fp.start_processing(text_q, nlp_q, ui_q)
    qe.start_processing(nlp_q, ui_q)

    try:
        # Turn 1
        text_q.put({"text": norm1, "is_partial": False, "correlation_id": "s2_1"})
        st1 = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                ev = ui_q.get(timeout=0.1)
                if ev.get("type") == "nlp_update" and ev.get("correlation_id") == "s2_1":
                    st1 = ev["state"]
                    break
            except queue.Empty:
                pass
        assert st1 is not None
        qe.current_state = st1
        p1 = rt.process_nlp_update(json.dumps(st1))
        assert p1.action == ActionType.CREATE
        assert p1.concept.lower() == "dna"
        assert p1.spatial.anchored is True and p1.spatial.anchor_type == AnchorType.HAND

        # Turn 2
        text_q.put({"text": norm2, "is_partial": False, "correlation_id": "s2_2"})
        st2 = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                ev = ui_q.get(timeout=0.1)
                if ev.get("type") == "nlp_update" and ev.get("correlation_id") == "s2_2":
                    st2 = ev["state"]
                    break
            except queue.Empty:
                pass
        assert st2 is not None
        p2 = rt.process_nlp_update(json.dumps(st2))
        assert p2.action == ActionType.ANIMATE
        assert p2.visual_id == p1.visual_id

        scene = make_scene_state(hand_available=True)
        f_a = np.full((720, 1280, 3), 80, dtype=np.uint8)
        f_b = np.full((720, 1280, 3), 80, dtype=np.uint8)
        demo._draw_visual_opportunity(f_a, scene, concept_label=live_state.active_concept, asset_store=store)
        time.sleep(0.18)
        demo._draw_visual_opportunity(f_b, scene, concept_label=live_state.active_concept, asset_store=store)
        assert int(np.count_nonzero(np.abs(f_a.astype(np.int16) - f_b.astype(np.int16)) > 5)) > 100
    finally:
        fp.stop_processing()
        qe.stop_processing()


def test_s3a_extended_600_frame_multithreaded_display_soak(isolated_generation_engine):
    """
    Scenario S3 (Part A): 600-frame multi-threaded display soak of LiveState +
    _draw_visual_opportunity + _draw_integration_hud with concurrent plan mutations
    (CREATE, ANIMATE, MOVE, UPDATE, REMOVE, unavailable 'head'/'planet').
    """
    import integration_live_demo as demo
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)
    scene = make_scene_state(hand_available=True)
    errors = []
    mutator_done = threading.Event()

    def _plan_driver():
        try:
            sequence = (
                make_nlp_json("display oxygen", entities=[{"id": "oxygen", "name": "oxygen", "class": "object", "status": "new_explicit"}]),
                make_nlp_json("make it rotate", intent="instructing", corefs=[{"text_reference": "it", "resolved_entity": "oxygen"}]),
                make_nlp_json("move it onto the table", intent="instructing", corefs=[{"text_reference": "it", "resolved_entity": "oxygen"}]),
                make_nlp_json("display DNA", entities=[{"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"}]),
                make_nlp_json("display planet", entities=[{"id": "planet", "name": "planet", "class": "object", "status": "new_explicit"}]),
                make_nlp_json("show head", entities=[{"id": "head", "name": "head", "class": "spatial_anchor", "status": "new_explicit"}]),
                make_nlp_json("remove oxygen", intent="instructing", entities=[{"id": "oxygen", "name": "oxygen", "class": "object", "status": "new_explicit"}]),
                make_nlp_json("remove DNA", intent="instructing", entities=[{"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"}]),
            )
            rt.process_vision_update(scene)
            for cycle in range(4):
                for raw in sequence:
                    rt.process_nlp_update(raw)
                    time.sleep(0.015)
        except Exception as exc:
            errors.append(exc)
        finally:
            mutator_done.set()

    worker = threading.Thread(target=_plan_driver, daemon=True)
    worker.start()

    rendered_frames = 0
    try:
        for fid in range(600):
            frame = np.full((720, 1280, 3), 75, dtype=np.uint8)
            transcript, is_partial, intent, intent_conf, entities, plan, active_concept = live_state.snapshot()
            demo._draw_visual_opportunity._frame_id = fid
            demo._draw_visual_opportunity(frame, scene, concept_label=active_concept, asset_store=store)
            demo._draw_integration_hud(frame, transcript, is_partial, intent, intent_conf, entities, plan)
            rendered_frames += 1
    except Exception as exc:
        errors.append(exc)
    finally:
        worker.join(timeout=10.0)

    assert not errors, f"600-frame soak failed: {errors!r}"
    assert rendered_frames == 600


def test_s3b_real_live_demo_run_highgui_soak_with_stalls(isolated_live_demo_env, monkeypatch):
    """
    Scenario S3 (Part B): Real integration_live_demo.run(timeout=2.2, show_hud=True)
    OpenCV HighGUI soak with periodic camera None stalls and live CREATE/ANIMATE/REMOVE plans.
    """
    demo = isolated_live_demo_env["demo"]
    trace_path = isolated_live_demo_env["trace_path"]

    monkeypatch.setattr(
        demo,
        "Camera",
        lambda *a, **k: SyntheticCamera(none_burst_start=4, none_every=9, frame_delay_sec=0.01),
    )
    monkeypatch.setattr(demo, "SceneBuilder", lambda *a, **k: StubSceneBuilder())

    def _scripted_nlp(mic_device, model_name, runtime, live_state, stop_event, trace):
        turns = (
            make_nlp_json("display oxygen", entities=[{"id": "oxygen", "name": "oxygen", "class": "object", "status": "new_explicit"}]),
            make_nlp_json("make it rotate", intent="instructing", corefs=[{"text_reference": "it", "resolved_entity": "oxygen"}]),
            make_nlp_json("remove oxygen", intent="instructing", entities=[{"id": "oxygen", "name": "oxygen", "class": "object", "status": "new_explicit"}]),
        )
        for raw in turns:
            if stop_event.wait(0.25):
                return
            live_state.update_nlp(json.loads(raw))
            runtime.process_nlp_update(raw)
        stop_event.wait(1.5)

    monkeypatch.setattr(demo, "_nlp_thread", _scripted_nlp)

    rc = demo.run(timeout=2.2, show_hud=True)
    assert rc == 0
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stages = {r.get("stage") for r in rows}
    assert "frame_ready_for_display" in stages
    assert "visualplan_action" in stages


def test_s4_quantitative_latency_benchmark_suite(
    speech_wav_cache,
    shared_whisper_model,
    isolated_generation_engine,
    isolated_live_demo_env,
    monkeypatch,
):
    """
    Scenario S4: Quantitative latency SLAs across ASR, FastProcessor (< 5 ms),
    warm 3D cache hit (< 5 ms), SoftwareRenderer3D 720p (p95 < 15 ms),
    and perception-decoupled display FPS when SceneBuilder takes ~90 ms.
    """
    from extraction.fast_processor import parse_simple_command
    from integration.generation.model3d import load_glb
    from integration.generation.renderer3d import SoftwareRenderer3D

    # 1. Deterministic NLP < 5 ms
    nlp_latencies_ms = []
    for cmd in ("display animal", "display oxygen", "display DNA on my hand", "remove animal"):
        for _ in range(5):
            t0 = time.perf_counter()
            res = parse_simple_command(cmd)
            nlp_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert res is not None
    assert float(np.percentile(nlp_latencies_ms, 95)) < 5.0

    # 2. Warm 3D cache hit < 5 ms
    engine, _ = isolated_generation_engine
    ie = engine.instant_engine
    ie.get_or_create_representation("dog", visual_id="bench_dog_cold")
    _, cache_hit_ms = ie.get_or_create_representation("dog", visual_id="bench_dog_warm")
    assert cache_hit_ms < 5.0, f"Warm cache hit too slow: {cache_hit_ms:.2f} ms"

    # 3. SoftwareRenderer3D p95 < 15 ms at 1280x720 (including high-poly oxygen_atom)
    renderer = SoftwareRenderer3D()
    canvas = np.full((720, 1280, 3), 85, dtype=np.uint8)
    bbox = (0.28, 0.18, 0.72, 0.78)
    for rel_path in ("animals/dog.glb", "biology/dna_double_helix.glb", "chemistry/oxygen_atom.glb"):
        model = load_glb(MODELS_DIR / rel_path)
        renderer.render(canvas, model, bbox=bbox, t=0.0)
        render_times = []
        for i in range(30):
            t0 = time.perf_counter()
            assert renderer.render(canvas, model, bbox=bbox, t=i * 0.03)
            render_times.append((time.perf_counter() - t0) * 1000.0)
        p95_ms = float(np.percentile(render_times, 95))
        assert p95_ms < 15.0, f"{rel_path} p95 render latency {p95_ms:.2f} ms >= 15.0 ms"

    # 4. ASR latency bounded (< 3.0s)
    pcm, sr = load_wav_int16(speech_wav_cache("display animal"))
    t0 = time.perf_counter()
    txt, _ = shared_whisper_model.transcribe(
        pcm_int16_to_float32(pad_pcm_silence(pcm, 0.55, 0.75, sr)), beam_size=5
    )
    asr_sec = time.perf_counter() - t0
    assert "animal" in normalize_asr_text(txt)
    assert asr_sec < 3.0

    # 5. Perception-decoupled display FPS under slow (90 ms) perception
    demo = isolated_live_demo_env["demo"]
    trace_path = isolated_live_demo_env["trace_path"]
    slow_scene_builder = StubSceneBuilder(process_delay_sec=0.09)

    monkeypatch.setattr(demo, "Camera", lambda *a, **k: SyntheticCamera(frame_delay_sec=0.005))
    monkeypatch.setattr(demo, "SceneBuilder", lambda *a, **k: slow_scene_builder)
    monkeypatch.setattr(
        demo,
        "_nlp_thread",
        lambda mic_device, model_name, runtime, live_state, stop_event, trace: stop_event.wait(1.8),
    )

    run_sec = 1.8
    assert demo.run(timeout=run_sec, show_hud=False) == 0
    rows = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    display_frames = sum(1 for r in rows if r.get("stage") == "frame_ready_for_display")
    display_fps = display_frames / run_sec
    assert slow_scene_builder.process_calls >= 3
    assert display_fps >= 18.0, (
        f"Display FPS ({display_fps:.1f}) appears coupled to 90ms perception ({slow_scene_builder.process_calls} calls)"
    )


def test_s5_full_r4_offline_zero_paid_api_enforcement(
    speech_wav_cache,
    shared_whisper_model,
    isolated_generation_engine,
    r4_network_and_paid_api_guard,
):
    """
    Scenario S5: Full multi-turn offline pipeline under scrubbed keys, blocked google.genai,
    spied FluxCloudProvider, and non-loopback network tripwire.
    """
    import integration_live_demo as demo
    from extraction.fast_processor import parse_simple_command
    from integration.multimodal_fusion.schemas import ActionType
    from integration.runtime.multimodal_runtime import MultimodalRuntime

    engine, store = isolated_generation_engine
    live_state = demo.LiveState(generation_engine=engine)
    rt = MultimodalRuntime(on_plan_emitted=live_state.update_plan)
    scene = make_scene_state(hand_available=True)
    rt.process_vision_update(scene)

    for phrase in ("display animal", "display DNA on my hand", "display planet", "remove animal"):
        pcm, sr = load_wav_int16(speech_wav_cache(phrase))
        txt, _ = shared_whisper_model.transcribe(
            pcm_int16_to_float32(pad_pcm_silence(pcm, 0.55, 0.75, sr)), beam_size=5
        )
        norm = normalize_asr_text(txt)
        nlp_state = parse_simple_command(norm)
        if nlp_state is None:
            continue
        plan = rt.process_nlp_update(json.dumps(nlp_state))
        frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
        demo._draw_visual_opportunity(frame, scene, concept_label=live_state.active_concept, asset_store=store)
        assert plan.action in (ActionType.CREATE, ActionType.UPDATE, ActionType.REMOVE, ActionType.NONE)

    assert not r4_network_and_paid_api_guard["violations"]
    assert not r4_network_and_paid_api_guard["flux_calls"]
