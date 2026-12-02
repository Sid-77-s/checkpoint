"""Focused tests for local, non-blocking transform animation playback."""
import time

import numpy as np
import pytest

from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
from integration.generation.geometry_primitives import create_uv_sphere
from integration.generation.model3d import Model3D, ModelNode3D


def _model():
    root = ModelNode3D(name="earth", mesh=create_uv_sphere(name="planet"))
    moon = ModelNode3D(name="moon", mesh=create_uv_sphere(radius=0.2, name="moon_mesh"),
                       position=np.array([1.0, 0.0, 0.0], dtype=np.float32))
    root.add_child(moon)
    return Model3D(concept="fixture", root=root)


def test_rotation_runs_in_background_and_keeps_visual_identity():
    model = _model()
    engine = AnimationEngine(update_hz=120)
    try:
        engine.register("visual-1", model)
        before = model.root.rotation.copy()
        started = time.perf_counter()
        track = engine.start("visual-1", AnimationConfig(AnimationType.ROTATE, speed=2, transition_seconds=0))
        assert time.perf_counter() - started < 0.1
        time.sleep(0.06)
        assert model.root.rotation[1] != pytest.approx(before[1])
        assert model.visual_id is None  # controller leaves identity ownership to the representation engine
        assert engine.status("visual-1")["tracks"][0]["track_id"] == track
    finally:
        engine.shutdown()


def test_animation_diagnostics_correlate_events_and_never_block_updates():
    model = _model()
    engine = AnimationEngine(update_hz=120)
    sink_entered = __import__("threading").Event()
    release_sink = __import__("threading").Event()
    events = []

    def slow_sink(event):
        sink_entered.set()
        release_sink.wait(timeout=1.0)
        events.append(event)

    try:
        engine.register("visual-diag", model)
        engine.set_diagnostic_sink(slow_sink)
        started = time.perf_counter()
        track_id = engine.start(
            "visual-diag", AnimationConfig(AnimationType.ROTATE, transition_seconds=0),
            request_id="request-diag",
        )
        assert time.perf_counter() - started < 0.1
        assert sink_entered.wait(timeout=0.5)
        time.sleep(0.06)
        assert model.root.rotation[1] != pytest.approx(0.0)
        assert engine.status("visual-diag")["tracks"][0]["track_id"] == track_id
        assert engine._diagnostic_queue.qsize() > 0
    finally:
        release_sink.set()
        engine.shutdown()


def test_animation_diagnostic_emits_correlated_accept_start_and_transform_events():
    model = _model()
    engine = AnimationEngine(update_hz=120)
    events = []
    event_seen = __import__("threading").Event()

    def collect(event):
        events.append(event)
        if event.get("stage") == "animation_transform":
            event_seen.set()

    try:
        engine.register("visual-events", model)
        engine.set_diagnostic_sink(collect)
        track_id = engine.start(
            "visual-events", AnimationConfig(AnimationType.ROTATE, transition_seconds=0),
            request_id="request-events",
        )
        assert event_seen.wait(timeout=1.5)
        stages = [event["stage"] for event in events]
        assert "animation_command_accepted" in stages
        assert "animation_started" in stages
        transform = next(event for event in events if event["stage"] == "animation_transform")
        assert transform["visual_id"] == "visual-events"
        assert transform["request_id"] == "request-events"
        assert transform["track_id"] == track_id
        assert len(transform["rotation"]) == 3
    finally:
        engine.shutdown()


def test_pause_resume_stop_and_multiple_tracks():
    model = _model()
    engine = AnimationEngine(update_hz=120)
    try:
        engine.register("visual-2", model)
        rotate = engine.start("visual-2", AnimationConfig(AnimationType.ROTATE, transition_seconds=0.3))
        bounce = engine.start("visual-2", AnimationConfig(AnimationType.BOUNCE, transition_seconds=0.3))
        assert len(engine.status("visual-2")["tracks"]) == 2
        time.sleep(0.05)
        assert engine.pause("visual-2")
        frozen_rotation = model.root.rotation.copy()
        frozen_position = model.root.position.copy()
        time.sleep(0.05)
        assert np.allclose(model.root.rotation, frozen_rotation)
        assert np.allclose(model.root.position, frozen_position)
        assert engine.resume("visual-2", rotate)
        time.sleep(0.05)
        assert not np.allclose(model.root.rotation, frozen_rotation)
        assert engine.stop("visual-2")
        assert np.allclose(model.root.rotation, np.zeros(3))
        assert np.allclose(model.root.position, np.zeros(3))
        assert not model.animation_suspended
        assert engine.status("visual-2")["tracks"] == []
        assert bounce != rotate
    finally:
        engine.shutdown()


def test_speed_adjustments_preserve_active_track_identity_and_phase():
    model = _model()
    engine = AnimationEngine(update_hz=120)
    try:
        engine.register("speed-visual", model)
        track_id = engine.start(
            "speed-visual", AnimationConfig(AnimationType.SPIN, speed=1.0, transition_seconds=0)
        )
        track = engine._states["speed-visual"].tracks[track_id]
        started_at = track.started_at
        time.sleep(0.04)
        assert engine.adjust_speed("speed-visual", 1.25)
        assert engine.adjust_speed("speed-visual", 1.25)
        assert engine.adjust_speed("speed-visual", 0.8)
        assert engine.status("speed-visual")["tracks"] == [
            {"track_id": track_id, "type": "spin", "paused": False, "finished": False}
        ]
        assert track.started_at == started_at
        assert track.config.speed == pytest.approx(1.25)
        assert engine.stop("speed-visual")
        assert engine.status("speed-visual")["tracks"] == []
    finally:
        engine.shutdown()


def test_orbit_compatibility_and_named_pivot():
    model = _model()
    engine = AnimationEngine(update_hz=120)
    try:
        engine.register("solar", model)
        invalid = AnimationConfig(AnimationType.ORBIT)
        compatible, reasons = engine.compatible("solar", invalid)
        assert not compatible and "requires target_node and pivot_node" in reasons[0]
        orbit = AnimationConfig(AnimationType.ORBIT, speed=3, transition_seconds=0,
                                target_node="moon", pivot_node="earth")
        assert engine.compatible("solar", orbit)[0]
        start = model.find_node("moon").position.copy()
        engine.start("solar", orbit)
        time.sleep(0.08)
        assert not np.allclose(model.find_node("moon").position, start)
    finally:
        engine.shutdown()


def test_stop_suppresses_model_intrinsic_animation():
    model = _model()
    model.animation_fn = lambda current, t: current.root.rotation.__setitem__(0, t)
    model.get_all_meshes_with_transforms(0.5)
    assert model.root.rotation[0] == pytest.approx(0.5)
    engine = AnimationEngine()
    try:
        engine.register("v", model)
        engine.start("v", AnimationConfig(AnimationType.ROTATE, transition_seconds=0))
        assert model.animation_suspended
        assert engine.stop("v")
        stopped = model.root.rotation.copy()
        model.get_all_meshes_with_transforms(2.0)
        assert model.animation_suspended
        assert np.allclose(model.root.rotation, stopped)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("kind", list(AnimationType))
def test_animation_types_update_existing_transforms(kind):
    model = _model()
    engine = AnimationEngine()
    try:
        engine.register("v", model)
        before = {name: (node.position.copy(), node.rotation.copy(), node.scale.copy())
                  for name, node in engine._nodes(model).items()}
        cfg = AnimationConfig(kind, transition_seconds=0, target_node="moon" if kind == AnimationType.ORBIT else None,
                              pivot_node="earth" if kind == AnimationType.ORBIT else None)
        ok, reasons = engine.compatible("v", cfg)
        assert ok, reasons
        assert engine.start("v", cfg)
        time.sleep(0.04)
        after = engine._nodes(model)
        assert any(not np.allclose(before[name][0], node.position) or
                   not np.allclose(before[name][1], node.rotation) or
                   not np.allclose(before[name][2], node.scale)
                   for name, node in after.items()), kind
    finally:
        engine.shutdown()


def test_instant_engine_animation_reuses_existing_geometry(tmp_path):
    from integration.generation.instant_engine import InstantRepresentationEngine

    engine = InstantRepresentationEngine(library_dir=tmp_path)
    try:
        model, _ = engine.get_or_create_representation("apple", visual_id="persistent-apple")
        vertex_count = sum(len(mesh.vertices) for mesh, _ in model.get_all_meshes_with_transforms())
        engine.animate_representation("persistent-apple", AnimationConfig(AnimationType.HOVER, transition_seconds=0))
        time.sleep(0.04)
        same, _ = engine.get_or_create_representation("apple", visual_id="persistent-apple")
        assert same is model
        assert same.visual_id == "persistent-apple"
        assert sum(len(mesh.vertices) for mesh, _ in same.get_all_meshes_with_transforms()) == vertex_count
    finally:
        engine.shutdown()
