"""Milestone M1 unit tests for expanded FastProcessor deterministic & stateful command parsing."""
import json
import queue
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent  # sandbox
_PARENT = _ROOT.parent  # nlp
_REPO = _PARENT.parent.parent
for p in (str(_REPO), str(_ROOT), str(_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from integration.adapters.nlp_adapter import NlpAdapter
from sandbox.extraction.fast_processor import FastProcessor, parse_simple_command
from sandbox.utils.validator import NLPValidator


@pytest.mark.parametrize(
    "text,expected_name,expected_intent,expected_anchor,expected_color,expected_anim",
    [
        ("now show jupiter", "jupiter", "demonstrating", None, None, None),
        ("please display animal", "animal", "demonstrating", None, None, None),
        ("can you show me a red apple?", "apple", "demonstrating", None, "red", None),
        ("display DNA on my head", "dna", "demonstrating", "head", None, None),
        ("there is DNA on my head", "dna", "demonstrating", "head", None, None),
        ("I have a football on my hand", "football", "demonstrating", "hand", None, None),
        ("show me an apple on my left hand", "apple", "demonstrating", "hand", None, None),
        ("animate apple to spin", "apple", "instructing", None, None, "spinning"),
        ("spin the apple", "apple", "instructing", None, None, "spinning"),
        ("make the dog bounce", "dog", "instructing", None, None, "bouncing"),
        ("change apple to blue", "apple", "instructing", None, "blue", None),
    ],
)
def test_m1_expanded_stateless_commands_and_schema(
    text, expected_name, expected_intent, expected_anchor, expected_color, expected_anim
):
    validator = NLPValidator()
    t0 = time.perf_counter_ns()
    result = parse_simple_command(text)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    assert result is not None, f"Expected deterministic parse for {text!r}"
    assert elapsed_ms < 5.0
    valid, err = validator.validate_output(result)
    assert valid, f"Schema validation failed for {text!r}: {err}"

    # Verify NlpAdapter compatibility
    adapted = NlpAdapter.adapt(json.dumps(result))
    assert adapted.entities[0].name == expected_name
    assert result["speaker_activity"][0]["intent"] == expected_intent

    rels = result["semantic_graph"]["relationships"]
    if expected_anchor:
        assert any(r["predicate"] == "anchored_on" and r["object"] == expected_anchor for r in rels)
    if expected_color:
        assert any(r["predicate"] == "color" and r["object"] == expected_color for r in rels)
    if expected_anim:
        assert any(r["predicate"] == "animation" and r["object"] == expected_anim for r in rels)


@pytest.mark.parametrize(
    "text",
    [
        "there is a dog outside",
        "we have animal",
        "I have a dog",
        "can you grab me a cup of coffee?",
        "move apple left",
        "show me a red apple and a blue car",
    ],
)
def test_non_ar_or_ambiguous_phrases_still_fall_back_to_qwen(text):
    assert parse_simple_command(text) is None


def test_fast_processor_stateful_followup_loop_and_cleanup():
    """FastProcessor resolves pronoun follow-ups in < 1 ms without hitting nlp_queue."""
    fp = FastProcessor()
    text_q = queue.Queue()
    nlp_q = queue.Queue()
    ui_q = queue.Queue()
    validator = NLPValidator()

    fp.start_processing(text_q, nlp_q, ui_q)
    try:
        commands = [
            "display apple",
            "make it spin",
            "make it spin faster",
            "make it blue",
            "move it on my hand",
            "stop the animation",
            "remove it",
        ]
        for idx, cmd in enumerate(commands):
            text_q.put({"text": cmd, "is_partial": False, "correlation_id": idx})

        # After removal, a pronoun follow-up must fall back to nlp_queue
        text_q.put({"text": "make it rotate", "is_partial": False, "correlation_id": 99})

        nlp_updates = []
        deadline = time.time() + 3.0
        while time.time() < deadline and (len(nlp_updates) < len(commands) or nlp_q.empty()):
            try:
                msg = ui_q.get(timeout=0.05)
                if msg.get("type") == "nlp_update":
                    nlp_updates.append(msg)
            except queue.Empty:
                pass

        assert len(nlp_updates) == len(commands)
        for msg in nlp_updates:
            assert msg["parser"] == "deterministic"
            assert msg["parser_ms"] < 5.0
            valid, err = validator.validate_output(msg["state"])
            assert valid, err

        # Follow-ups should emit coreference pointing to 'apple'
        assert nlp_updates[1]["state"]["coreference_resolutions"] == [
            {"text_reference": "it", "resolved_entity": "apple"}
        ]
        assert nlp_updates[3]["state"]["semantic_graph"]["relationships"][0]["object"] == "blue"
        assert nlp_updates[4]["state"]["semantic_graph"]["relationships"][0]["object"] == "hand"
        assert nlp_updates[5]["state"]["semantic_graph"]["relationships"][0]["object"] == "stop"

        # Subsequent orphan pronoun command queued to Qwen
        fallback_item = nlp_q.get(timeout=1.0)
        assert fallback_item["text"] == "make it rotate"
        assert nlp_q.empty()
    finally:
        fp.stop_processing()
