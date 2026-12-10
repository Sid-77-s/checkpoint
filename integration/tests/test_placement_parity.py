"""Placement, anchor, renderer, asset store, and generation-error parity tests (M1)."""
from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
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

import integration_live_demo as _demo
from extraction.fast_processor import parse_simple_command
from integration.adapters.asset_store import ConceptAssetStore, render_box_and_asset
from integration.generation import GenerationEngine
from integration.generation.animation_engine import AnimationConfig, AnimationType
from integration.generation.models_ordinary import OrdinaryObject3DBuilder
from integration.generation.renderer3d import SoftwareRenderer3D
from integration.multimodal_fusion.schemas import ActionType, AnchorType, SpatialInfo, VisualPlan
from integration.runtime.multimodal_runtime import MultimodalRuntime
from integration.web.session import LiveMirrorSession
from MagicMirror_Visualisation.src.perception.models import (
    ActivityState,
    Gesture,
    HandData,
    Landmark,
    PerceptionResult,
    PoseData,
    SceneState,
    VisualOpportunity,
    VisualOpportunityState,
    VisualOpportunityType,
)


def _deterministic_nlp_starter(session: LiveMirrorSession) -> None:
    session.mic = SimpleNamespace(
        audio_queue=queue.Queue(),
        is_listening=True,
        stop_listening=lambda: None,
    )
    session.asr = SimpleNamespace(
        stop_transcribing=lambda: None,
        _in_speech=False,
        audio_buffer=np.array([], dtype=np.float32),
        _preroll_buffer=np.array([], dtype=np.float32),
        silence_duration=0.0,
        _speech_duration=0.0,
    )
    session.fast_proc.start_processing(session.text_queue, session.nlp_queue, session.ui_queue)


def _make_pose_scene(
    *,
    frame_id: int = 1,
    nose_xy: tuple[float, float] = (0.36, 0.28),
    pointing_xy: tuple[float, float] | None = None,
    hand_xy: tuple[float, float] | None = None,
) -> SceneState:
    lms = [Landmark(x=nose_xy[0], y=nose_xy[1], z=0.0, visibility=0.95) for _ in range(33)]
    # Face landmarks 0..10 around nose
    lms[0] = Landmark(x=nose_xy[0], y=nose_xy[1], z=0.0, visibility=0.95)
    lms[2] = Landmark(x=nose_xy[0] - 0.03, y=nose_xy[1] - 0.02, z=0.0, visibility=0.95)
    lms[5] = Landmark(x=nose_xy[0] + 0.03, y=nose_xy[1] - 0.02, z=0.0, visibility=0.95)
    lms[7] = Landmark(x=nose_xy[0] - 0.05, y=nose_xy[1], z=0.0, visibility=0.95)
    lms[8] = Landmark(x=nose_xy[0] + 0.05, y=nose_xy[1], z=0.0, visibility=0.95)
    # Shoulders & hips
    lms[11] = Landmark(x=nose_xy[0] - 0.12, y=nose_xy[1] + 0.16, z=0.0, visibility=0.95)
    lms[12] = Landmark(x=nose_xy[0] + 0.12, y=nose_xy[1] + 0.16, z=0.0, visibility=0.95)
    lms[23] = Landmark(x=nose_xy[0] - 0.10, y=nose_xy[1] + 0.45, z=0.0, visibility=0.95)
    lms[24] = Landmark(x=nose_xy[0] + 0.10, y=nose_xy[1] + 0.45, z=0.0, visibility=0.95)

    hands = ()
    if hand_xy is not None:
        hlms = tuple(Landmark(x=hand_xy[0], y=hand_xy[1], z=0.0) for _ in range(21))
        hands = (HandData(handedness="Right", landmarks=hlms),)

    opp = None
    right_g = Gesture.NONE
    if pointing_xy is not None:
        right_g = Gesture.POINTING
        px, py = pointing_xy
        opp = VisualOpportunity(
            state=VisualOpportunityState.AVAILABLE,
            type=VisualOpportunityType.POINTING_TARGET,
            available=True,
            bbox=(px - 0.10, py - 0.10, px + 0.10, py + 0.10),
            center=(px, py),
            width=0.20,
            height=0.20,
            score=0.95,
            source="right_hand",
            reason="Pointing target",
            region_label="RAY_TARGET",
            detector_ms=1.0,
        )
    elif hand_xy is not None:
        hx, hy = hand_xy
        opp = VisualOpportunity(
            state=VisualOpportunityState.AVAILABLE,
            type=VisualOpportunityType.ON_HAND,
            available=True,
            bbox=(hx - 0.08, hy - 0.08, hx + 0.08, hy + 0.08),
            center=(hx, hy),
            width=0.16,
            height=0.16,
            score=0.9,
            source="right_hand",
            reason="Palm anchor",
            region_label="PALM_CENTER",
            detector_ms=1.0,
        )

    return SceneState(
        frame_id=frame_id,
        timestamp=time.monotonic(),
        human_perception=PerceptionResult(
            frame_id=frame_id,
            capture_timestamp=time.monotonic(),
            perception_start=0.0,
            perception_end=0.001,
            pose=PoseData(landmarks=tuple(lms)),
            hands=hands,
        ),
        activity=ActivityState(left_hand_gesture=Gesture.NONE, right_hand_gesture=right_g),
        visual_opportunity=opp,
    )


def _nlp_json(text: str, *, intent: str = "demonstrating", entities=None, rels=None, corefs=None) -> str:
    return json.dumps({
        "timestamp": time.time(),
        "is_partial": False,
        "text_segment": text,
        "speaker_activity": [{"intent": intent, "confidence": 1.0}],
        "semantic_graph": {
            "entities": entities or [],
            "relationships": rels or [],
            "quantities": [],
        },
        "explicit_information": [],
        "inferred_information": [],
        "coreference_resolutions": corefs or [],
        "explanation_state": {"current_topic": "test", "active_concept": "test", "recent_entities": []},
    })


# ---------------------------------------------------------------------------
# 1. Renderer3D Screen-Anchor Offset Neutralization & Animation Preservation
# ---------------------------------------------------------------------------


def test_renderer3d_centers_mesh_inside_bbox_when_root_position_holds_screen_coords(tmp_path):
    store = ConceptAssetStore()
    gen = GenerationEngine(asset_store=store, asset_dir=tmp_path)
    try:
        model, _ = gen.instant_engine.get_or_create_representation("apple", visual_id="apple")
        # Simulate MOVE updating root.position to normalized screen coordinates near top-right
        screen_pos = [0.8, 0.2, 0.0]
        gen.update_representation("apple", {"position": screen_pos})
        assert np.allclose(model.root.position, screen_pos)

        # Render inside a left-lower bbox; mesh must stay centered inside this bbox!
        bbox = (0.10, 0.50, 0.40, 0.90)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        rendered = SoftwareRenderer3D().render(frame, model, bbox=bbox, t=0.0)
        assert rendered is True

        ys, xs = np.where(np.any(frame > 0, axis=2))
        assert xs.size > 50
        x1, y1, x2, y2 = int(0.10 * 640), int(0.50 * 480), int(0.40 * 640), int(0.90 * 480)
        assert xs.min() >= x1 and xs.max() <= x2
        assert ys.min() >= y1 and ys.max() <= y2

        # Rendered centroid must be near the center of bbox, not shifted diagonally out
        cx_px = float(xs.mean())
        cy_px = float(ys.mean())
        bbox_cx = 0.5 * (x1 + x2)
        bbox_cy = 0.5 * (y1 + y2)
        assert abs(cx_px - bbox_cx) < (x2 - x1) * 0.22
        assert abs(cy_px - bbox_cy) < (y2 - y1) * 0.22

        # Bounce animation must still apply vertical local displacement inside bbox
        gen.animate_representation("apple", AnimationConfig(type=AnimationType.BOUNCE, speed=2.0))
        frame_anim = np.zeros((480, 640, 3), dtype=np.uint8)
        assert SoftwareRenderer3D().render(frame_anim, model, bbox=bbox, t=0.5) is True
        ys_a, xs_a = np.where(np.any(frame_anim > 0, axis=2))
        assert xs_a.min() >= x1 and xs_a.max() <= x2
        assert ys_a.min() >= y1 and ys_a.max() <= y2
        # Bounce moves upward (smaller pixel y) relative to static t=0
        assert float(ys_a.mean()) < cy_px - 3.0
    finally:
        gen.shutdown(wait=True)


def test_renderer3d_direct_root_position_without_metadata_stays_centered():
    model = OrdinaryObject3DBuilder()._build_apple("apple")
    model.root.position[:] = [0.85, 0.15, 0.0]

    bbox = (0.15, 0.15, 0.45, 0.45)
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    assert SoftwareRenderer3D().render(frame, model, bbox=bbox, t=0.0) is True
    ys, xs = np.where(np.any(frame > 0, axis=2))
    assert xs.size > 50
    x1, y1, x2, y2 = int(0.15 * 320), int(0.15 * 320), int(0.45 * 320), int(0.45 * 320)
    assert abs(float(xs.mean()) - 0.5 * (x1 + x2)) < (x2 - x1) * 0.25
    assert abs(float(ys.mean()) - 0.5 * (y1 + y2)) < (y2 - y1) * 0.25


# ---------------------------------------------------------------------------
# 2. Spoken Anchor & Placement Parity (VisualPlanner, LiveState, Session)
# ---------------------------------------------------------------------------


def test_spoken_anchors_resolve_deterministically_against_scene_state(tmp_path):
    scene = _make_pose_scene(frame_id=5, nose_xy=(0.36, 0.34), hand_xy=(0.72, 0.62))
    store = ConceptAssetStore()
    gen = GenerationEngine(asset_store=store, asset_dir=tmp_path)
    runtime = MultimodalRuntime()
    live = _demo.LiveState(generation_engine=gen)
    try:
        from integration.multimodal_fusion.visual_planner import VisualPlanner
        VisualPlanner.register_scene_state(scene)
        runtime.process_vision_update(scene)

        # CREATE on head: uses pose/face_bbox crown above nose (y < nose.y) and applies spatial to LiveState
        head_payload = parse_simple_command("show me an apple on my head")
        head_plan = runtime.process_nlp_update(json.dumps(head_payload))
        assert head_plan.action == ActionType.CREATE
        assert head_plan.spatial.anchored is True
        assert head_plan.spatial.anchor_id == "head"
        assert head_plan.spatial.position is not None
        assert abs(head_plan.spatial.position[0] - 0.36) < 0.05
        assert head_plan.spatial.position[1] < 0.34
        live.update_plan(head_plan, scene_state=scene)
        assert live.active_anchor_target == "head"
        model = store.get_asset("apple").model_3d
        assert np.allclose(model.root.position, head_plan.spatial.position)

        # MOVE to desk: lower-center surface zone (~0.5, 0.72)
        desk_payload = parse_simple_command("move apple on the desk")
        desk_plan = runtime.process_nlp_update(json.dumps(desk_payload))
        assert desk_plan.action == ActionType.MOVE
        assert desk_plan.spatial.anchor_id == "desk"
        assert desk_plan.spatial.position[0] == pytest.approx(0.50, abs=0.02)
        assert desk_plan.spatial.position[1] == pytest.approx(0.72, abs=0.02)
        live.update_plan(desk_plan, scene_state=scene)
        assert live.active_anchor_target == "desk"
        assert np.allclose(model.root.position, desk_plan.spatial.position)

        # MOVE next to person: beside pose bbox
        person_plan = runtime.process_nlp_update(_nlp_json(
            "Move it next to me",
            intent="instructing",
            rels=[{"subject": "apple", "predicate": "anchored_on", "object": "person", "type": "spatial", "confidence": 1.0}],
            corefs=[{"text_reference": "it", "resolved_entity": "apple"}],
        ))
        assert person_plan.action == ActionType.MOVE
        assert person_plan.spatial.anchor_id == "person"
        assert person_plan.spatial.position[0] > 0.48
        live.update_plan(person_plan, scene_state=scene)
        assert live.active_anchor_target == "person"

        # MOVE on hand: resolves to hand coordinates
        hand_payload = parse_simple_command("move apple on my hand")
        hand_plan = runtime.process_nlp_update(json.dumps(hand_payload))
        assert hand_plan.action == ActionType.MOVE
        assert hand_plan.spatial.anchor_type == AnchorType.HAND
        assert hand_plan.spatial.position[0] == pytest.approx(0.72, abs=0.05)
        assert hand_plan.spatial.position[1] == pytest.approx(0.62, abs=0.05)
    finally:
        gen.shutdown(wait=True)


def test_session_spoken_anchors_and_move_preserves_pointing_placement(tmp_path):
    class _TrackingDetector:
        def __init__(self) -> None:
            self.modes: list[str] = []
            self.reset_calls: int = 0
            self.placement_mode: str = "FREE_SPACE"

        def set_placement_mode(self, mode: str) -> None:
            assert mode in ("FREE_SPACE", "ON_HAND", "LOCKED")
            self.placement_mode = mode
            self.modes.append(mode)

        def reset_placement(self) -> None:
            self.reset_calls += 1

    detector = _TrackingDetector()
    scene_builder = SimpleNamespace(opportunity_detector=detector, open=lambda: None, close=lambda: None, process=lambda f: None)
    store = ConceptAssetStore(asset_dir=ROOT / "assets")
    gen = GenerationEngine(asset_store=store, asset_dir=ROOT / "assets")
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        scene_builder_factory=lambda: scene_builder,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    try:
        session.summon_concept("Saturn")
        pointing_scene = _make_pose_scene(frame_id=10, nose_xy=(0.35, 0.30), pointing_xy=(0.76, 0.41))
        session.ingest_scene_state(pointing_scene)

        # Spoken MOVE with pointing anchor ("Move it there") must NOT call reset_placement()
        resets_before = detector.reset_calls
        move_there_raw = json.loads(_nlp_json(
            "Move it there",
            intent="instructing",
            rels=[{"subject": "saturn", "predicate": "anchored_on", "object": "pointer", "type": "spatial", "confidence": 1.0}],
            corefs=[{"text_reference": "it", "resolved_entity": "saturn"}],
        ))
        plan_ptr = session._ingest_nlp_result(move_there_raw, parser="semantic", source="whisper")
        assert plan_ptr is not None and plan_ptr.action == ActionType.MOVE
        assert plan_ptr.spatial.anchor_type == AnchorType.POINTING
        assert detector.reset_calls == resets_before
        snap = session.get_state_snapshot()
        assert snap["vision"]["anchor_mode"] == "pointing"

        # Spoken anchor on head sets anchor_mode == "head" and uses pose head coords
        head_raw = parse_simple_command("put saturn on my head")
        plan_head = session._ingest_nlp_result(head_raw, parser="deterministic", source="ui")
        assert plan_head is not None and plan_head.spatial.anchor_id == "head"
        snap_head = session.get_state_snapshot()
        assert snap_head["vision"]["anchor_mode"] == "head"
        assert snap_head["vision"]["visual_opportunity"]["region_label"] == "ON_HEAD"

        # Spoken anchor on desk sets anchor_mode == "desk"
        desk_raw = parse_simple_command("move saturn on the desk")
        plan_desk = session._ingest_nlp_result(desk_raw, parser="deterministic", source="ui")
        assert plan_desk is not None and plan_desk.spatial.anchor_id == "desk"
        snap_desk = session.get_state_snapshot()
        assert snap_desk["vision"]["anchor_mode"] == "desk"
        assert snap_desk["vision"]["visual_opportunity"]["region_label"] == "ON_DESK"

        # Spoken anchor on hand sets detector placement_mode to ON_HAND
        hand_raw = parse_simple_command("move saturn on my hand")
        plan_hand = session._ingest_nlp_result(hand_raw, parser="deterministic", source="ui")
        assert plan_hand is not None and plan_hand.spatial.anchor_type == AnchorType.HAND
        assert detector.placement_mode == "ON_HAND"
        snap_hand = session.get_state_snapshot()
        assert snap_hand["vision"]["anchor_mode"] == "hand"
    finally:
        session.stop()


# ---------------------------------------------------------------------------
# 3. Generation Error Surfacing on JobState.FAILED
# ---------------------------------------------------------------------------


def test_generation_error_surfaced_on_missing_widget_in_livestate_and_session(tmp_path):
    store = ConceptAssetStore(asset_dir=ROOT / "assets")
    gen = GenerationEngine(asset_store=store, asset_dir=tmp_path)
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    sse_q = session.subscribe()
    try:
        raw = parse_simple_command("show me missing widget")
        plan = session._ingest_nlp_result(raw, parser="deterministic", source="ui")
        assert plan is not None and plan.action == ActionType.CREATE

        # Underlying engine must still fail (never fake a fallback cube)
        job = gen.get_job_status("missing widget")
        assert job is not None and job.status.value == "failed"

        # Session snapshot and LiveState must surface generation_error and clear active_visual_id
        snap = session.get_state_snapshot()
        assert snap["generation_error"] is not None
        assert "missing widget" in snap["generation_error"].lower()
        assert snap["active_visual_id"] is None
        assert session.live_state.generation_error == snap["generation_error"]

        # Pipeline SSE event must also include generation_error
        pipeline_events = []
        while not sse_q.empty():
            evt_name, payload_str = sse_q.get_nowait()
            if evt_name == "pipeline":
                pipeline_events.append(json.loads(payload_str))
        assert pipeline_events
        assert pipeline_events[-1]["generation_error"] == snap["generation_error"]

        # Subsequent valid summon clears generation_error
        snap_ok = session.summon_concept("Apple")
        assert snap_ok["generation_error"] is None
        assert snap_ok["active_concept"] == "Apple"
    finally:
        session.unsubscribe(sse_q)
        session.stop()


# ---------------------------------------------------------------------------
# 4. ConceptAssetStore Wrapper Parity (asset_dir, negative cache, grayscale)
# ---------------------------------------------------------------------------


def test_asset_store_wrapper_thread_safety_negative_cache_and_grayscale(tmp_path):
    img_path = tmp_path / "galaxy.png"
    gray = np.full((64, 64), 180, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), gray)

    store = ConceptAssetStore(asset_dir=tmp_path)
    # Grayscale image loaded from asset_dir and rendered cleanly
    asset = store.get_asset("galaxy")
    assert asset is not None and asset.is_valid_image
    canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    render_box_and_asset(canvas, (0.1, 0.1, 0.9, 0.9), "galaxy", asset)
    assert np.any(canvas[50:150, 50:150] > 0)

    # Negative cache prevents repeated disk misses until registered
    missing1 = store.get_asset("nonexistent_thing")
    assert missing1 is not None and missing1.status == "missing"
    assert "nonexistent_thing" in store._negative_cache
    store.register_asset("nonexistent_thing", np.full((16, 16, 3), 90, dtype=np.uint8))
    assert "nonexistent_thing" not in store._negative_cache
    assert store.has_valid_asset("nonexistent_thing")

    # Concurrent register/get/remove_visual safety
    errors = []

    def _worker(idx: int) -> None:
        try:
            for k in range(20):
                name = f"item_{(idx + k) % 5}"
                store.register_asset(name, np.full((8, 8, 3), 100, dtype=np.uint8))
                _ = store.get_asset(name)
                store.remove_visual(name)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert errors == []


# ---------------------------------------------------------------------------
# 5. Gate 2 Regression Tests
# ---------------------------------------------------------------------------


def test_renderer3d_direct_root_position_with_animation_engine_stays_centered():
    from integration.generation.animation_engine import AnimationEngine

    model = OrdinaryObject3DBuilder()._build_apple("apple")
    model.root.position[:] = [0.75, 0.77, 0.0]

    anim = AnimationEngine()
    try:
        anim.register("apple_direct", model)
        anim.start("apple_direct", AnimationConfig(type=AnimationType.BOUNCE, speed=2.0))

        bbox = (0.10, 0.20, 0.45, 0.65)
        frame0 = np.zeros((480, 640, 3), dtype=np.uint8)
        assert SoftwareRenderer3D().render(frame0, model, bbox=bbox, t=0.0) is True
        ys0, xs0 = np.where(np.any(frame0 > 0, axis=2))
        assert xs0.size > 50

        x1, y1, x2, y2 = int(0.10 * 640), int(0.20 * 480), int(0.45 * 640), int(0.65 * 480)
        bbox_cx = 0.5 * (x1 + x2)
        bbox_cy = 0.5 * (y1 + y2)
        assert abs(float(xs0.mean()) - bbox_cx) < (x2 - x1) * 0.20
        assert abs(float(ys0.mean()) - bbox_cy) < (y2 - y1) * 0.20

        frame_b = np.zeros((480, 640, 3), dtype=np.uint8)
        assert SoftwareRenderer3D().render(frame_b, model, bbox=bbox, t=0.5) is True
        ys_b, xs_b = np.where(np.any(frame_b > 0, axis=2))
        assert xs_b.min() >= x1 and xs_b.max() <= x2
        assert ys_b.min() >= y1 and ys_b.max() <= y2
        assert abs(float(xs_b.mean()) - bbox_cx) < (x2 - x1) * 0.20
        assert float(ys_b.mean()) < float(ys0.mean()) - 3.0
    finally:
        anim.shutdown()


def test_head_or_desk_override_does_not_clobber_live_pointing_on_move_there(tmp_path):
    store = ConceptAssetStore(asset_dir=ROOT / "assets")
    gen = GenerationEngine(asset_store=store, asset_dir=ROOT / "assets")
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    try:
        # 1. Create apple on head -> sets _anchor_override = ("head", ...)
        head_raw = parse_simple_command("put an apple on my head")
        plan_head = session._ingest_nlp_result(head_raw, parser="deterministic", source="ui")
        assert plan_head is not None and plan_head.action == ActionType.CREATE
        assert session.get_state_snapshot()["vision"]["anchor_mode"] == "head"

        # 2. Live scene arrives with POINTING_TARGET at (0.78, 0.42) while head override is active
        pointing_scene = _make_pose_scene(frame_id=22, nose_xy=(0.35, 0.24), pointing_xy=(0.78, 0.42))
        session.ingest_scene_state(pointing_scene)

        # 3. User says "Move it there" -> must resolve to live POINTING_TARGET (0.78, 0.42), not head (0.35, 0.24)
        move_raw = json.loads(_nlp_json(
            "Move it there",
            intent="instructing",
            rels=[{"subject": "apple", "predicate": "anchored_on", "object": "pointer", "type": "spatial", "confidence": 1.0}],
            corefs=[{"text_reference": "it", "resolved_entity": "apple"}],
        ))
        plan_move = session._ingest_nlp_result(move_raw, parser="semantic", source="whisper")
        assert plan_move is not None and plan_move.action == ActionType.MOVE
        assert plan_move.spatial.anchor_type == AnchorType.POINTING
        assert plan_move.spatial.position[0] == pytest.approx(0.78, abs=1e-3)
        assert plan_move.spatial.position[1] == pytest.approx(0.42, abs=1e-3)

        snap = session.get_state_snapshot()
        assert snap["vision"]["anchor_mode"] == "pointing"
        assert snap["vision"]["visual_opportunity"]["center"][0] == pytest.approx(0.78, abs=1e-3)
        assert snap["vision"]["visual_opportunity"]["center"][1] == pytest.approx(0.42, abs=1e-3)
    finally:
        session.stop()


def test_failed_create_with_spoken_anchor_does_not_mutate_anchor_mode(tmp_path):
    store = ConceptAssetStore(asset_dir=ROOT / "assets")
    gen = GenerationEngine(asset_store=store, asset_dir=tmp_path)
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    try:
        assert session.get_state_snapshot()["vision"]["anchor_mode"] == "auto"
        bad_raw = parse_simple_command("show me missing widget on my head")
        plan = session._ingest_nlp_result(bad_raw, parser="deterministic", source="ui")
        assert plan is not None and plan.action == ActionType.CREATE

        snap = session.get_state_snapshot()
        assert snap["generation_error"] is not None
        assert snap["active_visual_id"] is None
        assert snap["vision"]["anchor_mode"] == "auto"
        assert session._anchor_override is None
    finally:
        session.stop()

