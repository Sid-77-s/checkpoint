"""Milestone M1 tests for VisualPlanner spatial_anchor filtering and animation control."""
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for p in (str(_REPO), str(_REPO / "MagicMirror_Visualisation"), str(_REPO / "magic_mirror_nlp" / "nlp" / "sandbox")):
    if p not in sys.path:
        sys.path.insert(0, p)

from extraction.fast_processor import FastProcessor
from integration.multimodal_fusion.schemas import ActionType
from integration.runtime.multimodal_runtime import MultimodalRuntime


def _nlp_json(text: str, intent: str, entities: list, corefs: list = None, rels: list = None) -> str:
    return json.dumps({
        "timestamp": 12345.0,
        "is_partial": False,
        "text_segment": text,
        "speaker_activity": [{"intent": intent, "confidence": 0.9}],
        "semantic_graph": {
            "entities": entities,
            "relationships": rels or [],
            "quantities": [],
        },
        "coreference_resolutions": corefs or [],
        "explanation_state": {"current_topic": "test", "active_concept": "test", "recent_entities": []},
    })


def test_spatial_anchor_head_before_dna_selects_dna():
    runtime = MultimodalRuntime()
    nlp_json = _nlp_json(
        "It's DNA on my head.",
        "demonstrating",
        entities=[
            {"id": "head", "name": "head", "class": "spatial_anchor", "status": "new_explicit"},
            {"id": "DNA", "name": "DNA", "class": "object", "status": "new_explicit"},
        ],
    )
    plan = runtime.process_nlp_update(nlp_json)
    assert plan.action == ActionType.CREATE
    assert plan.concept == "DNA"
    assert plan.visual_id == "DNA"


def test_anchor_noun_mislabeled_object_before_dna_still_selects_dna():
    runtime = MultimodalRuntime()
    nlp_json = _nlp_json(
        "It's DNA on my head.",
        "demonstrating",
        entities=[
            {"id": "head", "name": "head", "class": "object", "status": "new_explicit"},
            {"id": "DNA", "name": "DNA", "class": "object", "status": "new_explicit"},
        ],
    )
    plan = runtime.process_nlp_update(nlp_json)
    assert plan.action == ActionType.CREATE
    assert plan.concept == "DNA"


def test_standalone_table_object_still_creates():
    runtime = MultimodalRuntime()
    nlp_json = _nlp_json(
        "show me a table",
        "demonstrating",
        entities=[{"id": "table", "name": "table", "class": "object", "status": "new_explicit"}],
    )
    plan = runtime.process_nlp_update(nlp_json)
    assert plan.action == ActionType.CREATE
    assert plan.concept == "table"


def test_bare_spatial_anchor_emits_none():
    runtime = MultimodalRuntime()
    nlp_json = _nlp_json(
        "on my hand",
        "demonstrating",
        entities=[{"id": "hand", "name": "hand", "class": "spatial_anchor", "status": "new_explicit"}],
    )
    plan = runtime.process_nlp_update(nlp_json)
    assert plan.action == ActionType.NONE


def test_put_it_on_hand_moves_active_visual_not_hand():
    runtime = MultimodalRuntime()
    runtime.process_nlp_update(
        _nlp_json(
            "Imagine a dog.",
            "hypothetical",
            entities=[{"id": "dog_1", "name": "dog", "class": "animal", "status": "new_explicit"}],
        )
    )
    plan = runtime.process_nlp_update(
        _nlp_json(
            "Put it on my hand.",
            "instructing",
            entities=[{"id": "hand", "name": "hand", "class": "spatial_anchor", "status": "new_explicit"}],
            corefs=[{"text_reference": "it", "resolved_entity": "dog_1"}],
        )
    )
    assert plan.action == ActionType.MOVE
    assert plan.visual_id == "dog_1"


def test_stop_pause_resume_the_animation_phrases():
    runtime = MultimodalRuntime()
    runtime.process_nlp_update(
        _nlp_json(
            "Display apple",
            "demonstrating",
            entities=[{"id": "apple", "name": "apple", "class": "object", "status": "new_explicit"}],
        )
    )
    for phrase, expected_state in (
        ("Stop the animation.", "stop"),
        ("Pause the animation.", "pause"),
        ("Resume the animation.", "resume"),
    ):
        plan = runtime.process_nlp_update(
            _nlp_json(
                phrase,
                "instructing",
                entities=[],
                corefs=[{"text_reference": "it", "resolved_entity": "apple"}],
            )
        )
        assert plan.action == ActionType.ANIMATE
        assert plan.animation is not None
        assert plan.animation.type == expected_state
        assert plan.animation.state == expected_state


def test_fast_processor_to_visual_planner_multiturn_lifecycle():
    fp = FastProcessor()
    runtime = MultimodalRuntime()

    p1 = runtime.process_nlp_update(json.dumps(fp.parse_command("display apple")))
    assert p1.action == ActionType.CREATE
    assert p1.concept == "apple"

    p2 = runtime.process_nlp_update(json.dumps(fp.parse_command("make it spin")))
    assert p2.action == ActionType.ANIMATE
    assert p2.visual_id == "apple"
    assert p2.animation.type == "spin"

    p3 = runtime.process_nlp_update(json.dumps(fp.parse_command("stop the animation")))
    assert p3.action == ActionType.ANIMATE
    assert p3.visual_id == "apple"
    assert p3.animation.type == "stop"

    p4 = runtime.process_nlp_update(json.dumps(fp.parse_command("make it blue")))
    assert p4.action == ActionType.UPDATE
    assert "color:blue" in p4.semantic_state.properties

    p5 = runtime.process_nlp_update(json.dumps(fp.parse_command("remove it")))
    assert p5.action == ActionType.REMOVE
    assert p5.visual_id == "apple"
