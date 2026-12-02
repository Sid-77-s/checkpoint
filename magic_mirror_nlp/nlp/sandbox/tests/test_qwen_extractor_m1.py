"""Milestone M1 tests for QwenExtractor warmup, queue coalescing, head exclusion, and R4 compliance."""
import inspect
import json
import queue
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parent.parent  # sandbox
_PARENT = _ROOT.parent  # nlp
for p in (str(_ROOT), str(_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sandbox.extraction import fast_processor as fast_processor_mod
from sandbox.extraction import qwen_extractor as qwen_extractor_mod
from sandbox.extraction.qwen_extractor import QwenExtractor


def test_warmup_succeeds_and_is_non_fatal_when_ollama_offline():
    extractor = QwenExtractor()
    with patch("sandbox.extraction.qwen_extractor.ollama.chat", return_value={"message": {"content": "{}"}}) as chat:
        assert extractor.warmup() is True
        assert chat.call_args.kwargs["options"]["num_predict"] == 1
        assert chat.call_args.kwargs["keep_alive"] == "30m"

    with patch("sandbox.extraction.qwen_extractor.ollama.chat", side_effect=ConnectionError("offline")):
        assert extractor.warmup() is False


def test_process_loop_coalesces_stale_queue_items_to_latest():
    extractor = QwenExtractor()
    nlp_q = queue.Queue()
    ui_q = queue.Queue()

    first_started = threading.Event()
    allow_first_finish = threading.Event()
    processed_texts = []

    def fake_chat(*args, **kwargs):
        user_msg = kwargs["messages"][1]["content"]
        if "first utterance" in user_msg:
            first_started.set()
            allow_first_finish.wait(timeout=2.0)
        processed_texts.append(user_msg)
        return {
            "message": {
                "content": json.dumps({
                    "speaker_activity": [{"intent": "demonstrating", "confidence": 0.9}],
                    "semantic_graph": {
                        "entities": [{"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"}],
                        "relationships": [],
                        "quantities": [],
                    },
                    "explicit_information": [],
                    "inferred_information": [],
                    "coreference_resolutions": [],
                    "explanation_state": {"current_topic": "DNA", "active_concept": "DNA", "recent_entities": ["dna"]},
                })
            }
        }

    with patch("sandbox.extraction.qwen_extractor.ollama.chat", side_effect=fake_chat), patch.object(
        extractor, "warmup", return_value=True
    ), patch.object(extractor, "save_state"):
        extractor.start_processing(nlp_q, ui_q)
        try:
            nlp_q.put({"text": "first utterance", "correlation_id": 1, "enqueued_ns": time.perf_counter_ns()})
            assert first_started.wait(timeout=2.0)

            # While item 1 is blocked, enqueue stale item 2 and newest item 3
            nlp_q.put({"text": "stale second utterance", "correlation_id": 2, "enqueued_ns": time.perf_counter_ns()})
            nlp_q.put({"text": "latest third utterance", "correlation_id": 3, "enqueued_ns": time.perf_counter_ns()})
            allow_first_finish.set()

            results = []
            deadline = time.time() + 3.0
            while len(results) < 2 and time.time() < deadline:
                try:
                    results.append(ui_q.get(timeout=0.1))
                except queue.Empty:
                    pass

            assert len(results) == 2
            assert results[0]["correlation_id"] == 1
            assert results[1]["correlation_id"] == 3
            assert not any("stale second utterance" in m for m in processed_texts)
        finally:
            allow_first_finish.set()
            extractor.stop_processing()


def test_head_and_spatial_anchor_excluded_from_coref_and_active_concept():
    previous = {
        "semantic_graph": {
            "entities": [
                {"id": "head", "name": "head", "class": "spatial_anchor"},
                {"id": "dna", "name": "DNA", "class": "object"},
            ]
        },
        "explanation_state": {"active_concept": "head"},
    }
    result = {
        "semantic_graph": {"relationships": []},
        "coreference_resolutions": [{"text_reference": "it", "resolved_entity": "head"}],
    }
    QwenExtractor._normalize_references_and_updates(result, json.dumps(previous), "Make it spin")
    assert result["coreference_resolutions"] == [{"text_reference": "it", "resolved_entity": "dna"}]

    # Offline fallback on "It's DNA on my head." should not bind active_concept to "head"
    extractor = QwenExtractor()
    offline_resp = {
        "message": {
            "content": json.dumps({
                "speaker_activity": [{"intent": "demonstrating", "confidence": 0.9}],
                "semantic_graph": {
                    "entities": [
                        {"id": "head", "name": "head", "class": "spatial_anchor", "status": "new_explicit"},
                        {"id": "dna", "name": "DNA", "class": "object", "status": "new_explicit"},
                    ],
                    "relationships": [],
                    "quantities": [],
                },
                "explanation_state": {"current_topic": "DNA", "active_concept": "head", "recent_entities": ["dna"]},
            })
        }
    }
    with patch("sandbox.extraction.qwen_extractor.ollama.chat", return_value=offline_resp):
        parsed, _ = extractor.extract("It's DNA on my head.", "", False)
    assert parsed["explanation_state"]["active_concept"] == "DNA"


def test_short_utterance_uses_bounded_num_predict_and_zero_paid_apis():
    extractor = QwenExtractor()
    with patch("sandbox.extraction.qwen_extractor.ollama.chat", return_value={"message": {"content": "{}"}}) as chat:
        extractor.extract("Show dog", "", False)
    assert chat.call_args.kwargs["options"]["num_predict"] == 224

    # R4 check: never import or reference paid Gemini/Flux providers in M1 modules
    qwen_src = inspect.getsource(qwen_extractor_mod)
    fast_src = inspect.getsource(fast_processor_mod)
    for forbidden in ("GeminiExtractor", "google.genai", "FluxCloudProvider"):
        assert forbidden not in qwen_src
        assert forbidden not in fast_src
