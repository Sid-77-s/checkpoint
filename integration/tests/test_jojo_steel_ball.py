"""Focused tests for the JoJo (Gyro Zeppeli's Steel Ball) Easter egg."""
from __future__ import annotations

import json
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SANDBOX = _ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"
if str(_SANDBOX) not in sys.path:
    sys.path.insert(0, str(_SANDBOX))

from config import DEFAULT_WHISPER_PROMPT
from extraction.fast_processor import (
    FastProcessor,
    match_steel_ball_trigger,
    normalize_trigger_text,
    parse_simple_command,
)
from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
from integration.generation.engine import GenerationEngine
from integration.generation.instant_engine import InstantRepresentationEngine
from integration.generation.renderer3d import SoftwareRenderer3D
from integration.multimodal_fusion.schemas import (
    ActionType,
    AnchorInfo,
    AnchorType,
    NormalizedVisionEvent,
    VisualOpportunityType,
)
from integration.runtime.multimodal_runtime import MultimodalRuntime


@pytest.mark.parametrize("utterance", [
    "Steel Ball",
    "The Steel Ball",
    "Green Steel Ball",
    "Gyro",
    "Gyro Zeppeli",
    "JoJo",
    "jojo",
    "JOJO!",
    "Jo Jo",
    "Jo  Jo!",
    "J-O",
    "  j - o . ",
    "Joe Joe",
    "Joe, Joe!",
    "Steel Ball Run",
    "Spin the Steel Ball",
    "Show me the Steel Ball",
    "Summon the Steel Ball",
    "Hey JoJo",
    "Show me JoJo",
    "Activate JoJo",
])
def test_jojo_trigger_case_insensitive(utterance):
    assert match_steel_ball_trigger(utterance) is not None
    state = parse_simple_command(utterance)
    assert state is not None
    entities = state["semantic_graph"]["entities"]
    assert len(entities) == 1
    assert entities[0]["name"] == "steel ball"
    assert entities[0]["id"] == "steel_ball"


@pytest.mark.parametrize("utterance", [
    "mojo",
    "show me jojoba oil",
    "sojourn in the desert",
    "my mojo is back",
    "steel industry",
    "show me steel industry",
    "basketball",
    "show me a basketball",
    "balloon",
    "red balloon",
    "gyroscope",
    "I met Joe Joe yesterday",
])
def test_jojo_word_boundary_no_false_positives(utterance):
    assert match_steel_ball_trigger(utterance) is None
    state = parse_simple_command(utterance)
    if state is not None:
        assert state["semantic_graph"]["entities"][0]["name"] != "steel ball"


def test_whisper_prompt_contains_steel_ball_vocabulary_hints():
    assert "Magic Mirror assistant." in DEFAULT_WHISPER_PROMPT
    for hint in ("JoJo", "Gyro Zeppeli", "Steel Ball", "Steel Ball Run"):
        assert hint in DEFAULT_WHISPER_PROMPT


def test_fast_processor_deduplicates_repeated_jojo_triggers(caplog):
    proc = FastProcessor()
    tq, nq, uq = queue.Queue(), queue.Queue(), queue.Queue()
    with caplog.at_level("INFO"):
        proc.start_processing(tq, nq, uq)
        try:
            tq.put({"text": "JoJo!", "is_partial": False, "timestamp": 1.0})
            tq.put({"text": "Jo Jo", "is_partial": False, "timestamp": 1.1})
            time.sleep(0.25)
            nlp_updates = []
            while not uq.empty():
                msg = uq.get_nowait()
                if msg.get("type") == "nlp_update":
                    nlp_updates.append(msg)
            assert len(nlp_updates) == 1
            assert nq.empty()
        finally:
            proc.stop_processing()
    assert "Steel Ball activated" in caplog.text
    assert "Duplicate Steel Ball trigger suppressed" in caplog.text
    assert normalize_trigger_text("  J - O! ") == "j-o"


@pytest.mark.parametrize("cmd,expected_intent", [
    ("remove jojo", "instructing"),
    ("remove the steel ball", "instructing"),
    ("move steel ball on my palm", "instructing"),
    ("move jojo on my hand", "instructing"),
])
def test_steel_ball_control_commands_resolve_to_steel_ball(cmd, expected_intent):
    state = parse_simple_command(cmd)
    assert state is not None
    assert state["semantic_graph"]["entities"][0]["name"] == "steel ball"
    assert state["speaker_activity"][0]["intent"] == expected_intent


def test_steel_ball_appearance_emerald_metallic_and_engraved_details(tmp_path):
    engine = InstantRepresentationEngine(library_dir=tmp_path / "models")
    try:
        model, _ = engine.get_or_create_representation("steel ball", visual_id="steel_ball")
        meshes = [m for m, _ in model.get_all_meshes_with_transforms(t=0.0)]
        names = [m.name for m in meshes]
        assert "steel_ball_body" in names
        assert any("engraved_band" in n for n in names)
        assert any("engraved_medallion" in n for n in names)

        body = next(m for m in meshes if m.name == "steel_ball_body")
        b, g, r = body.material.diffuse_color
        assert g > r and g > b  # Rich emerald green in BGR
        assert body.material.metallic >= 0.8
        assert body.material.roughness <= 0.35

        # Engraved details sit on the curved sphere surface (radius ~ 0.58 + offset)
        medallion = next(m for m in meshes if "engraved_medallion" in m.name)
        radii = np.linalg.norm(medallion.vertices, axis=1)
        assert np.all(radii > 0.57) and np.all(radii < 0.62)

        assert model.metadata["visual_quality"]["passed"] is True

        renderer = SoftwareRenderer3D()
        canvas = np.zeros((256, 256, 3), dtype=np.uint8)
        assert renderer.render(canvas, model, (0.1, 0.1, 0.9, 0.9))
        # Verify green channel is clearly visible in rendered pixels
        mask = canvas.sum(axis=2) > 0
        assert mask.sum() > 2000
        assert canvas[mask, 1].mean() > canvas[mask, 2].mean()
    finally:
        engine.shutdown()


def test_jojo_palm_anchoring_and_no_duplicate_spawning():
    runtime = MultimodalRuntime()
    vision = NormalizedVisionEvent(
        timestamp=1.0,
        frame_id=1,
        person_present=True,
        hand_present=True,
        hand_bbox=[0.4, 0.4, 0.6, 0.6],
        visual_anchor=AnchorInfo(
            available=True,
            type=VisualOpportunityType.ON_HAND,
            center=[0.5, 0.5],
            bbox=[0.4, 0.4, 0.6, 0.6],
            confidence=0.95,
        ),
    )
    runtime.engine.process_vision_update(vision)

    nlp1 = json.dumps(parse_simple_command("JoJo"))
    plan1 = runtime.process_nlp_update(nlp1)
    assert plan1 is not None
    assert plan1.action == ActionType.CREATE
    assert plan1.concept == "steel ball"
    assert plan1.visual_id == "steel_ball"
    assert plan1.spatial is not None
    assert plan1.spatial.anchored is True
    assert plan1.spatial.anchor_type == AnchorType.HAND

    # Repeated trigger does not spawn a duplicate CREATE
    nlp2 = json.dumps(parse_simple_command("Hey JoJo"))
    plan2 = runtime.process_nlp_update(nlp2)
    assert plan2 is not None
    assert plan2.action == ActionType.UPDATE
    assert plan2.visual_id == plan1.visual_id


def test_steel_ball_gradual_acceleration_continuous_without_reset(tmp_path):
    engine = InstantRepresentationEngine(library_dir=tmp_path / "models")
    try:
        model, _ = engine.get_or_create_representation("steel ball", visual_id="steel_ball")
        ae = engine.animation_engine
        status = ae.status("steel_ball")
        assert status["registered"] is True
        assert len(status["tracks"]) == 1
        assert status["tracks"][0]["type"] == "spin"

        # Deterministic sample of the acceleration curve across 0..7s
        with ae._lock:
            state = ae._states["steel_ball"]
            track = next(iter(state.tracks.values()))
            samples = []
            for dt in (0.5, 1.5, 2.5, 3.5, 5.0, 6.5, 7.5):
                ae._restore(state)
                ae._apply_track(state, track, track.started_at + dt, ae._nodes(model))
                samples.append(float(model.root.rotation[1]))

        # Angular velocity (delta per second) must monotonically increase up to 6s, then stay high
        deltas = [samples[i + 1] - samples[i] for i in range(len(samples) - 1)]
        assert deltas[0] < deltas[1] < deltas[2] < deltas[3] < deltas[4]
        assert deltas[5] > 20.0  # Max speed maintained after 6s
    finally:
        engine.shutdown()


def test_steel_ball_lifecycle_move_stop_and_remove(tmp_path):
    gen = GenerationEngine(asset_dir=tmp_path / "assets")
    try:
        model, _ = gen.instant_engine.get_or_create_representation("steel ball", visual_id="steel_ball")
        vid = model.visual_id
        assert vid == "steel_ball"

        # MOVE / UPDATE preserves visual_id and does not recreate
        updated = gen.update_representation(vid, {"position": [0.25, 0.35, 0.0], "scale": 1.2})
        assert updated is model
        assert updated.visual_id == vid

        # STOP stops active animation cleanly
        assert gen.stop_animation(vid) is True
        assert gen.instant_engine.animation_engine.status(vid)["tracks"] == []

        # REMOVE cleans up visual and animation track
        gen.remove_representation(vid)
        assert gen.instant_engine.animation_engine.status(vid)["registered"] is False
    finally:
        gen.shutdown()
