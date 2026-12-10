"""
integration_live_demo.py
========================
Milestone: REAL NLP + REAL VISION → REAL MULTIMODAL CONTEXT → REAL VISUAL PLAN

Smallest possible live demo wrapper around the EXISTING systems.
- Does NOT modify any existing Vision or NLP code.
- Does NOT add Three.js / any renderer.
- Does NOT generate any visual content.
- ONLY wires the existing pipelines together and adds a HUD on the camera frame.

Run from the project root:
    python integration_live_demo.py

Optional flags (same as the existing Vision demo):
    --device N       camera index (default 0)
    --backend dshow|msmf|any
    --mic-device N   microphone device index (default 1)
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import sys
import time
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Path setup — allows imports from both sub-projects without installation
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
_VIS_SRC = _ROOT / "MagicMirror_Visualisation"
_NLP_SANDBOX = _ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"
_NLP_PARENT = _ROOT / "magic_mirror_nlp" / "nlp"

for _p in [str(_ROOT), str(_VIS_SRC), str(_NLP_SANDBOX), str(_NLP_PARENT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Vision imports  (existing, unmodified)
# ---------------------------------------------------------------------------
from src.camera.capture import AsyncCameraReader, Camera, CameraError
from src.perception.scene import SceneBuilder

# ---------------------------------------------------------------------------
# NLP imports  (existing, unmodified)
# ---------------------------------------------------------------------------
from audio.microphone import MicrophoneInput
from asr.whisper_transcriber import WhisperTranscriber
from extraction.fast_processor import FastProcessor
from extraction.qwen_extractor import QwenExtractor
from config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_MIC_DEVICE_INDEX,
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_COMPUTE_TYPE,
)

# ---------------------------------------------------------------------------
# Integration imports  (existing, unmodified)
# ---------------------------------------------------------------------------
from integration.runtime.multimodal_runtime import MultimodalRuntime
from integration.multimodal_fusion.schemas import VisualPlan, ActionType, AnchorType
from integration.multimodal_fusion.visual_planner import VisualPlanner

# ---------------------------------------------------------------------------
# Asset rendering & Hybrid Generation Engine  (new, additive)
# ---------------------------------------------------------------------------
from integration.adapters.asset_store import (
    ConceptAssetStore,
    render_box_and_asset,
    format_concept_label,
    clip_text_to_width,
)
from integration.generation import (
    GenerationEngine,
    GenerationRequest,
    GenerationMode,
    JobState,
    QualityTier,
)
from integration.generation.animation_engine import AnimationConfig, AnimationType

from integration.generation.renderer3d import SoftwareRenderer3D

_CATALOGUE_DB = _ROOT / "assets" / "catalogue.db"
_ASSET_STORE = ConceptAssetStore(asset_dir=_ROOT / "assets")
_GEN_ENGINE = GenerationEngine(
    asset_store=_ASSET_STORE,
    asset_dir=_ROOT / "assets",
    catalogue_db=_CATALOGUE_DB if _CATALOGUE_DB.is_file() else None,
)
_3D_RENDERER = SoftwareRenderer3D()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("integration_demo")


class _LatencyTrace:
    """Append-only, low-cost stage timing records for one demo session."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.current_id: Optional[str] = None
        self._stream = path.open("a", encoding="utf-8")
        self._finalized_ns: dict = {}
        self._render_correlation_by_visual: dict = {}
        self._rendered_pairs: set = set()
        self._last_flush = time.perf_counter()
        self._closed = False

    def record(self, stage: str, *, correlation_id: Optional[str] = None,
               started_ns: Optional[int] = None, frame_id: Optional[int] = None,
               **fields) -> None:
        now_ns = time.perf_counter_ns()
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_ns": now_ns,
            "correlation_id": correlation_id or self.current_id,
            "stage": stage,
            "duration_ms": ((now_ns - started_ns) / 1_000_000.0) if started_ns is not None else None,
        }
        if frame_id is not None:
            row["frame_id"] = frame_id
        if stage == "transcript_finalized" and row["correlation_id"]:
            self._finalized_ns[row["correlation_id"]] = now_ns
            if len(self._finalized_ns) > 2048:
                oldest = next(iter(self._finalized_ns))
                self._finalized_ns.pop(oldest, None)
        row.update(fields)
        try:
            line = json.dumps(row, separators=(",", ":"), default=str) + "\n"
            with self._lock:
                if self._closed:
                    return
                if len(self._render_correlation_by_visual) > 2048:
                    self._render_correlation_by_visual.clear()
                if len(self._rendered_pairs) > 4096:
                    self._rendered_pairs.clear()
                self._stream.write(line)
                if time.perf_counter() - self._last_flush >= 1.0:
                    self._stream.flush()
                    self._last_flush = time.perf_counter()
        except OSError as exc:
            logger.warning("Latency trace write failed: %s", exc)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._stream.flush()
                self._stream.close()
                self._closed = True

    def first_render_start(self, correlation_id: Optional[str], visual_id: Optional[str]):
        if not correlation_id or not visual_id:
            return None
        key = (correlation_id, visual_id)
        if key in self._rendered_pairs:
            return None
        self._rendered_pairs.add(key)
        return self._finalized_ns.get(correlation_id)

# ---------------------------------------------------------------------------
# Display constants
# ---------------------------------------------------------------------------
_WINDOW          = "Magic Mirror — NLP + Vision Integration Demo"
_FONT            = cv2.FONT_HERSHEY_SIMPLEX
_FS_SMALL        = 0.48
_FS_LABEL        = 0.52
_FT              = 1
_LT              = cv2.LINE_AA
_LH              = 20

# Colours (BGR)
_C_SHADOW        = (10,  10,  10)
_C_TEXT          = (220, 220, 220)
_C_OPPORTUNITY   = (0, 220, 220)    # teal-yellow — matches existing demo
_C_BORDER        = _C_OPPORTUNITY   # border & badge color for 3D visual viewport
_C_NLP_PANEL     = (80,  220, 255)  # amber for NLP section
_C_FUSION_PANEL  = (100, 255, 100)  # green for fusion section
_C_NONE          = (120, 120, 120)  # grey for idle/NONE
_C_ACTION        = (50,  200, 255)  # bright for active action


# ---------------------------------------------------------------------------
# Shared live state
# ---------------------------------------------------------------------------
class LiveState:
    """Thread-safe container for latest NLP + multimodal data."""

    def __init__(
        self,
        generation_engine: Optional[GenerationEngine] = None,
        diagnostic_sink=None,
        on_state_change=None,
    ) -> None:
        self._lock = threading.Lock()
        self.transcript: str = ""
        self.is_partial: bool = False
        self.intent: str = "—"
        self.intent_conf: float = 0.0
        self.entities: list = []
        self.plan: Optional[VisualPlan] = None
        self.active_concept: Optional[str] = None
        self.active_visual_id: Optional[str] = None
        self.generation_error: Optional[str] = None
        self.active_anchor_target: Optional[str] = None
        self.active_anchor_bbox: Optional[tuple] = None
        self.gen_engine: Optional[GenerationEngine] = generation_engine or _GEN_ENGINE
        self.diagnostic_sink = diagnostic_sink
        self.on_state_change = on_state_change
        if self.gen_engine and diagnostic_sink:
            self.gen_engine.set_animation_diagnostic_sink(self._emit_diagnostic)

    def _notify_state_change(self, event_type: str, payload: dict) -> None:
        cb = self.on_state_change
        if cb is None:
            return
        try:
            cb(event_type, payload)
        except Exception as exc:
            logger.debug("on_state_change callback error: %s", exc)

    def _emit_diagnostic(self, event: dict) -> None:
        if not self.diagnostic_sink:
            return
        try:
            fields = dict(event)
            stage = fields.pop("stage")
            self.diagnostic_sink(stage, **fields)
        except Exception:
            pass

    def update_transcript(self, text: str, partial: bool) -> None:
        with self._lock:
            self.transcript = text
            self.is_partial = partial
        self._notify_state_change("transcript", {"text": text, "is_partial": partial})

    def update_nlp(self, raw_json: dict) -> None:
        with self._lock:
            acts = raw_json.get("speaker_activity", [])
            if acts:
                self.intent = acts[0].get("intent", "—")
                self.intent_conf = acts[0].get("confidence", 0.0)
            else:
                self.intent = "—"
                self.intent_conf = 0.0
            self.entities = raw_json.get("semantic_graph", {}).get("entities", [])
            # Sync transcript if the NLP state carries the processed text
            seg = raw_json.get("text_segment", "")
            if seg:
                self.transcript = seg
                self.is_partial = raw_json.get("is_partial", False)
        self._notify_state_change("nlp", {"raw_json": raw_json})

    @staticmethod
    def _is_valid_concept(concept: Optional[str]) -> bool:
        """
        Rejects concepts that are clearly spatial-anchor phrases or stop-word noise
        produced by the offline fallback extractor.
        Valid concepts are short (1-3 words), not pure preposition phrases, and not
        pure spatial anchors like 'on my hand' or 'in front of me'.
        """
        import re as _re
        if not concept:
            return False
        c = concept.strip().lower()
        if not c or c in ("", "—", "unknown", "none", "statement", "general", "concept"):
            return False
        # Reject strings starting with a spatial preposition
        _spatial_start = _re.compile(
            r'^(on|in|at|above|below|near|behind|in front of|next to|beside|over|under)\b'
        )
        if _spatial_start.match(c):
            return False
        # Reject pure anchor words
        _pure_anchors = {"hand", "palm", "wrist", "finger", "fingers", "arm", "head", "face",
                         "desk", "table", "surface", "floor", "wall", "screen",
                         "my hand", "your hand", "my head", "your head"}
        if c in _pure_anchors:
            return False
        # Reject excessively long compound phrases (> 3 words usually indicates a sentence fragment)
        if len(c.split()) > 4:
            return False
        return True

    @staticmethod
    def _extract_anchor_target(plan: VisualPlan) -> Optional[str]:
        if plan is None:
            return None
        if plan.spatial is not None:
            cand = getattr(plan.spatial, "anchor_target", None) or getattr(plan.spatial, "anchor_id", None)
            if isinstance(cand, str) and cand.strip():
                return cand.strip().lower()
        rels = list(getattr(plan.semantic_state, "relationships", []) or []) if plan.semantic_state else []
        for r in rels:
            rs = str(r).lower()
            if "_anchored_on_" in rs:
                return rs.rsplit("_anchored_on_", 1)[-1].strip()
        return None

    def _sync_anchor_state_locked(self, plan: VisualPlan, scene_state=None) -> None:
        anchor_target = self._extract_anchor_target(plan)
        if anchor_target == "auto":
            self.active_anchor_target = None
            self.active_anchor_bbox = None
            return
        if anchor_target in ("hand", "desk", "head", "person", "pointer"):
            self.active_anchor_target = anchor_target
            if anchor_target in ("desk", "head", "person", "pointer"):
                _atype, _center, bbox, _pmode = VisualPlanner.resolve_anchor_position(
                    anchor_target,
                    scene_state=scene_state,
                )
                self.active_anchor_bbox = bbox
            else:
                self.active_anchor_bbox = None
            return
        if plan.spatial and plan.spatial.anchored and plan.spatial.position and len(plan.spatial.position) >= 2:
            if plan.spatial.anchor_type == AnchorType.HAND:
                self.active_anchor_target = "hand"
                self.active_anchor_bbox = None
            elif plan.spatial.anchor_type == AnchorType.POINTING:
                self.active_anchor_target = "pointer"
                cx, cy = float(plan.spatial.position[0]), float(plan.spatial.position[1])
                self.active_anchor_bbox = VisualPlanner._clamp_bbox(cx, cy, 0.22, 0.20)

    def update_plan(self, plan: VisualPlan, correlation_id: Optional[str] = None, scene_state=None) -> None:
        with self._lock:
            self.plan = plan
            if not plan:
                return
            self._emit_diagnostic({"stage": "visualplan_action", "request_id": plan.event_id,
                                   "correlation_id": correlation_id,
                                   "action": getattr(plan.action, "value", plan.action),
                                   "visual_id": plan.visual_id,
                                   "animation_type": getattr(plan.animation, "type", None) if plan.animation else None})

            color_names = {
                "red": (0, 0, 220), "blue": (220, 0, 0), "green": (0, 170, 0),
                "yellow": (0, 220, 220), "black": (0, 0, 0), "white": (220, 220, 220),
                "orange": (0, 140, 255), "purple": (160, 40, 160), "pink": (180, 150, 230),
                "brown": (40, 80, 130), "gray": (128, 128, 128), "grey": (128, 128, 128),
            }

            if plan.action == ActionType.REMOVE:
                target_id = plan.visual_id or self.active_visual_id
                if self.gen_engine and target_id:
                    self.gen_engine.remove_representation(target_id)
                self.active_concept = None
                self.active_visual_id = None
                self.generation_error = None
                self.active_anchor_target = None
                self.active_anchor_bbox = None

            elif plan.action == ActionType.CREATE:
                if self._is_valid_concept(plan.concept):
                    cleaned = plan.concept.strip()
                    self.generation_error = None
                    failed_msg: Optional[str] = None
                    if self.gen_engine:
                        rep_type = plan.representation.type.value if plan.representation else None
                        req = GenerationRequest(
                            concept=cleaned,
                            visual_id=plan.visual_id,
                            representation_type=rep_type,
                        )
                        job = self.gen_engine.request_generation(req)
                        job_status = getattr(getattr(job, "status", None), "value", getattr(job, "status", None))
                        if job is not None and (job.status == JobState.FAILED or job_status == "failed"):
                            failed_msg = (
                                getattr(job, "error", None)
                                or getattr(getattr(job, "result", None), "error_message", None)
                                or f"Representation unavailable for '{cleaned}'."
                            )

                    if failed_msg is not None:
                        self.generation_error = str(failed_msg)
                        self.active_concept = cleaned
                        self.active_visual_id = None
                        self.active_anchor_target = None
                        self.active_anchor_bbox = None
                    else:
                        self.active_concept = cleaned
                        self.active_visual_id = plan.visual_id
                        self._sync_anchor_state_locked(plan, scene_state=scene_state)
                        if self.gen_engine and plan.visual_id:
                            updates: dict = {}
                            if plan.spatial is not None:
                                if plan.spatial.scale is not None:
                                    updates["scale"] = plan.spatial.scale
                                if plan.spatial.position is not None:
                                    updates["position"] = plan.spatial.position
                            for prop in (plan.semantic_state.properties if plan.semantic_state else []):
                                name, _, value = prop.partition(":")
                                if name.casefold() == "color" and value.casefold() in color_names:
                                    updates["color"] = color_names[value.casefold()]
                                    break
                            if updates:
                                self.gen_engine.update_representation(plan.visual_id, updates)

            elif plan.action == ActionType.MOVE:
                # Spatial placement comes from the fused vision/spatial plan. Reuse its model.
                self.generation_error = None
                target_id = plan.visual_id or self.active_visual_id
                if target_id:
                    self.active_visual_id = target_id
                self._sync_anchor_state_locked(plan, scene_state=scene_state)
                if self.gen_engine and target_id and plan.spatial:
                    self.gen_engine.update_representation(target_id, {
                        "scale": plan.spatial.scale,
                        "position": plan.spatial.position,
                    })
                if self.active_concept is None and self._is_valid_concept(plan.concept):
                    self.active_concept = plan.concept.strip()

            elif plan.action == ActionType.UPDATE:
                target_id = plan.visual_id or self.active_visual_id
                has_active_rep = False
                if target_id:
                    if self.active_visual_id == target_id or self.gen_engine is None:
                        has_active_rep = True
                    else:
                        get_model_fn = getattr(self.gen_engine, "get_model", None)
                        if callable(get_model_fn):
                            has_active_rep = get_model_fn(target_id) is not None
                        else:
                            instant_engine = getattr(self.gen_engine, "instant_engine", None)
                            active_visuals = getattr(instant_engine, "_active_visuals", None)
                            if isinstance(active_visuals, dict):
                                has_active_rep = target_id in active_visuals

                if not has_active_rep:
                    cleaned = (
                        plan.concept.strip()
                        if self._is_valid_concept(plan.concept)
                        else (self.active_concept or target_id or "concept")
                    )
                    if not self.generation_error:
                        self.generation_error = f"Representation unavailable for '{cleaned}'."
                    self.active_visual_id = None
                    self.active_anchor_target = None
                    self.active_anchor_bbox = None
                    if self._is_valid_concept(plan.concept):
                        self.active_concept = plan.concept.strip()
                else:
                    self.generation_error = None
                    self._sync_anchor_state_locked(plan, scene_state=scene_state)
                    if self.gen_engine and target_id:
                        scale = plan.spatial.scale if plan.spatial else None
                        pos = plan.spatial.position if plan.spatial else None
                        updates = {"scale": scale, "position": pos}
                        for prop in (plan.semantic_state.properties if plan.semantic_state else []):
                            name, _, value = prop.partition(":")
                            if name.casefold() == "color" and value.casefold() in color_names:
                                updates["color"] = color_names[value.casefold()]
                        self.gen_engine.update_representation(target_id, updates)
                    if self._is_valid_concept(plan.concept):
                        self.active_concept = plan.concept.strip()

            elif plan.action == ActionType.ANIMATE:
                # ANIMATE preserves visual identity and active representation without re-creating
                self.generation_error = None
                if plan.visual_id:
                    self.active_visual_id = plan.visual_id
                if self._is_valid_concept(plan.concept):
                    self.active_concept = plan.concept.strip()
                animation_target = plan.visual_id or self.active_visual_id
                if self.gen_engine and animation_target and plan.animation:
                    command = (plan.animation.type or plan.animation.state or "").casefold()
                    state = (plan.animation.state or "").casefold()
                    controls = {"pause", "paused", "resume", "resumed", "stop", "stopped"}
                    if command in ("speed_up", "speed_down") or state in ("speed_up", "speed_down"):
                        adjustment = command if command in ("speed_up", "speed_down") else state
                        self.gen_engine.adjust_animation_speed(
                            animation_target, 1.25 if adjustment == "speed_up" else 0.8
                        )
                    elif command in controls or state in controls:
                        control = command if command in controls else state
                        if control in ("pause", "paused"):
                            self.gen_engine.pause_animation(animation_target)
                        elif control in ("resume", "resumed"):
                            self.gen_engine.resume_animation(animation_target)
                        else:
                            self.gen_engine.stop_animation(animation_target)
                    else:
                        requested = command if command in {x.value for x in AnimationType} else state
                        aliases = {"rotating": "rotate", "running": "bounce", "moving": "move",
                                   "standing": "stop", "orbiting": "orbit", "bouncing": "bounce",
                                   "falling": "fall", "hovering": "hover", "pulsing": "pulse",
                                   "swinging": "swing", "shaking": "shake", "spinning": "spin",
                                   "flipping": "flip", "scaling": "scale"}
                        requested = aliases.get(requested, requested)
                        if requested == "stop":
                            self.gen_engine.stop_animation(animation_target)
                        else:
                            try:
                                anim_enum = AnimationType(requested)
                                config = AnimationConfig(
                                    type=anim_enum, speed=plan.animation.speed,
                                    direction=plan.animation.direction, intensity=plan.animation.intensity,
                                    transition_seconds=plan.animation.transition_seconds,
                                    axis=plan.animation.axis, distance=plan.animation.distance,
                                    loop=plan.animation.loop, target_node=plan.animation.target_node,
                                    pivot_node=plan.animation.pivot_node,
                                )
                                self.gen_engine.animate_representation(
                                    animation_target, config, request_id=plan.event_id
                                )
                            except (ValueError, TypeError):
                                pass

            elif plan.action not in (ActionType.NONE, None):
                if self._is_valid_concept(plan.concept):
                    self.active_concept = plan.concept.strip()
        self._notify_state_change("plan", {"plan": plan, "correlation_id": correlation_id})

    def snapshot(self):
        with self._lock:
            return (
                self.transcript,
                self.is_partial,
                self.intent,
                self.intent_conf,
                list(self.entities),
                self.plan,
                self.active_concept,
            )


# ---------------------------------------------------------------------------
# Diagnostic monitor  (TEMPORARY — boundary probe only)
# ---------------------------------------------------------------------------

class _DiagMonitor:
    """
    Attaches to the existing queues via thin put/get wrappers.
    Prints one heartbeat line per second for each boundary.
    Prints transcript / NLP event lines only when the value changes.
    No existing NLP or Vision files are modified.
    """

    def __init__(self, trace: Optional[_LatencyTrace] = None):
        self._lock = threading.Lock()
        self.trace = trace
        self._ids_by_text: dict = {}
        self._qwen_started_ns: dict = {}

        # A — microphone callback counters
        self.mic_chunks:  int   = 0      # audio_queue.put calls
        self.mic_samples: int   = 0      # int16 samples received
        self.mic_rms_acc: float = 0.0    # running RMS accumulator (sum of rms)
        self.mic_rms_n:   int   = 0

        # B — Whisper input counters
        self.wh_chunks_consumed: int = 0  # audio_queue.get calls by Whisper

        # C — Whisper output / text_queue
        self.wh_partials: int = 0
        self.wh_finals:   int = 0
        self._last_transcript: str = ""

        # D — nlp_queue (FastProcessor → Qwen)
        self.nlp_q_puts: int = 0

        # E — ui_queue puts (all types emitted by sub-threads)
        self.ui_puts: int = 0
        self._last_nlp_event_type: str = ""

        # Heartbeat timing
        self._last_hb: float = time.monotonic()

    # ------------------------------------------------------------------
    # Boundary A — microphone → audio_queue
    # ------------------------------------------------------------------
    def wrap_mic_put(self, original_put):
        """Returns a replacement for audio_queue.put that counts samples."""
        mon = self
        def _put(item, *args, **kwargs):
            chunk_bytes, _ = item
            int_data  = np.frombuffer(chunk_bytes, dtype=np.int16)
            float_data = int_data.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(float_data ** 2))) if len(float_data) else 0.0
            with mon._lock:
                mon.mic_chunks  += 1
                mon.mic_samples += len(int_data)
                mon.mic_rms_acc += rms
                mon.mic_rms_n   += 1
            return original_put(item, *args, **kwargs)
        return _put

    # ------------------------------------------------------------------
    # Boundary B — Whisper reading from audio_queue
    # ------------------------------------------------------------------
    def wrap_audio_q_get(self, original_get):
        """Returns a replacement for audio_queue.get that counts Whisper reads."""
        mon = self
        def _get(*args, **kwargs):
            result = original_get(*args, **kwargs)
            with mon._lock:
                mon.wh_chunks_consumed += 1
            return result
        return _get

    # ------------------------------------------------------------------
    # Boundary C — Whisper → text_queue (transcripts)
    # ------------------------------------------------------------------
    def wrap_text_q_put(self, original_put):
        """Returns a replacement for text_queue.put that logs transcripts."""
        mon = self
        def _put(item, *args, **kwargs):
            text       = item.get("text", "") if isinstance(item, dict) else ""
            is_partial = item.get("is_partial", True) if isinstance(item, dict) else True
            label = "partial" if is_partial else "final"
            if not is_partial and mon.trace:
                corr_id = str(uuid.uuid4())
                with mon._lock:
                    mon._ids_by_text[text.strip()] = corr_id
                if isinstance(item, dict):
                    item = dict(item)
                    item["correlation_id"] = corr_id
                    item["finalized_ns"] = time.perf_counter_ns()
                mon.trace.current_id = corr_id
                mon.trace.record("speech_endpoint", correlation_id=corr_id, text_chars=len(text),
                                 endpoint_source="whisper_final_transcript")
                mon.trace.record("transcript_finalized", correlation_id=corr_id, text_chars=len(text))
            with mon._lock:
                if is_partial:
                    mon.wh_partials += 1
                else:
                    mon.wh_finals += 1
                changed = (text != mon._last_transcript)
                if changed:
                    mon._last_transcript = text
            if changed:
                print("[WHISPER] %s: '%s'" % (label, text[:120]))
            return original_put(item, *args, **kwargs)
        return _put

    # ------------------------------------------------------------------
    # Boundary D — FastProcessor → nlp_queue
    # ------------------------------------------------------------------
    def wrap_nlp_q_put(self, original_put):
        """Returns a replacement for nlp_queue.put that logs Qwen inputs."""
        mon = self
        def _put(item, *args, **kwargs):
            text = item.get("text", "")[:80] if isinstance(item, dict) else str(item)[:80]
            with mon._lock:
                mon.nlp_q_puts += 1
                n = mon.nlp_q_puts
                corr_id = item.get("correlation_id") if isinstance(item, dict) else None
            if mon.trace:
                start_ns = time.perf_counter_ns()
                if corr_id:
                    with mon._lock:
                        mon._qwen_started_ns[corr_id] = start_ns
                mon.trace.record("qwen_extraction_start", correlation_id=corr_id,
                                 text_chars=len(text))
            print("[FAST→QWEN] #%d  text: '%s'" % (n, text))
            return original_put(item, *args, **kwargs)
        return _put

    # ------------------------------------------------------------------
    # Boundary E — ui_queue puts (Qwen + FastProcessor → demo loop)
    # ------------------------------------------------------------------
    def wrap_ui_q_put(self, original_put):
        """Returns a replacement for ui_queue.put that logs event types."""
        mon = self
        def _put(item, *args, **kwargs):
            msg_type = item.get("type", "unknown") if isinstance(item, dict) else "unknown"
            if mon.trace and msg_type == "nlp_update":
                state = item.get("state", {})
                text = state.get("text_segment", "")
                with mon._lock:
                    corr_id = item.get("correlation_id") or mon._ids_by_text.get(text.strip())
                if corr_id:
                    mon.trace.current_id = corr_id
                    parser = item.get("parser", "qwen")
                    if parser == "deterministic":
                        mon.trace.record("fast_parser_complete", correlation_id=corr_id,
                                         parser_ms=item.get("parser_ms"))
                    else:
                        with mon._lock:
                            started_ns = mon._qwen_started_ns.pop(corr_id, None)
                        mon.trace.record("qwen_extraction_complete", correlation_id=corr_id,
                                         started_ns=started_ns,
                                         extraction_ms=(item.get("latency", 0) * 1000),
                                         queue_wait_ms=item.get("queue_wait_ms"),
                                         **item.get("ollama_metrics", {}))
            with mon._lock:
                mon.ui_puts += 1
                changed = (msg_type != mon._last_nlp_event_type)
                if changed:
                    mon._last_nlp_event_type = msg_type
            if changed or msg_type == "nlp_update":
                snippet = ""
                if msg_type == "nlp_update":
                    state = item.get("state", {})
                    seg = state.get("text_segment", "")[:60]
                    snippet = " | text_segment='%s'" % seg
                print("[UI_Q] type='%s'%s" % (msg_type, snippet))
            return original_put(item, *args, **kwargs)
        return _put

    # ------------------------------------------------------------------
    # Heartbeat — call from main NLP thread loop (non-blocking)
    # ------------------------------------------------------------------
    def heartbeat(self):
        now = time.monotonic()
        with self._lock:
            elapsed = now - self._last_hb
            if elapsed < 1.0:
                return
            self._last_hb = now
            mic_chunks  = self.mic_chunks
            mic_samples = self.mic_samples
            mic_rms_avg = (self.mic_rms_acc / self.mic_rms_n) if self.mic_rms_n else 0.0
            wh_consumed = self.wh_chunks_consumed
            wh_part     = self.wh_partials
            wh_fin      = self.wh_finals
            nlp_puts    = self.nlp_q_puts
            ui_puts     = self.ui_puts

        print(
            "[MIC]     chunks=%d  samples=%d  avg_rms=%.5f" % (mic_chunks, mic_samples, mic_rms_avg)
        )
        print(
            "[WHISPER] consumed=%d  partials=%d  finals=%d" % (wh_consumed, wh_part, wh_fin)
        )
        print(
            "[PIPELINE] fast→qwen_puts=%d  ui_q_puts=%d" % (nlp_puts, ui_puts)
        )


# ---------------------------------------------------------------------------
# NLP pipeline thread
# ---------------------------------------------------------------------------

def _nlp_thread(
    mic_device: int,
    model_name: str,
    runtime: MultimodalRuntime,
    live_state: LiveState,
    stop_event: threading.Event,
    trace: Optional[_LatencyTrace] = None,
) -> None:
    """
    Runs the existing MicrophoneInput → WhisperTranscriber → FastProcessor
    → QwenExtractor pipeline in a background thread.
    For each finalised NLP JSON, calls runtime.process_nlp_update().
    """
    text_queue: queue.Queue = queue.Queue()
    nlp_queue:  queue.Queue = queue.Queue()
    ui_queue:   queue.Queue = queue.Queue()

    print("[NLP] Initialising microphone (device %d)…" % mic_device)
    mic = MicrophoneInput(device_index=mic_device)

    print("[NLP] Loading faster-whisper (%s)…" % DEFAULT_WHISPER_MODEL)
    asr = WhisperTranscriber(
        model_size=DEFAULT_WHISPER_MODEL,
        device=DEFAULT_WHISPER_DEVICE,
        compute_type=DEFAULT_WHISPER_COMPUTE_TYPE,
        device_index=mic_device,
    )

    fast_proc = FastProcessor()

    print("[NLP] Loading QwenExtractor (%s)…" % model_name)
    deep_proc = QwenExtractor(model_name=model_name)
    if hasattr(deep_proc, "warmup"):
        threading.Thread(target=deep_proc.warmup, daemon=True, name="qwen-warmup").start()

    # ── Attach diagnostic probes BEFORE starting threads ─────────────
    diag = _DiagMonitor(trace=trace)

    # Probe A: count what MicrophoneInput.callback puts into audio_queue
    mic.audio_queue.put = diag.wrap_mic_put(mic.audio_queue.put)

    mic.start_listening()

    # Probe B: count what Whisper reads from audio_queue
    mic.audio_queue.get = diag.wrap_audio_q_get(mic.audio_queue.get)

    # Probe C: count/log what Whisper puts into text_queue
    text_queue.put = diag.wrap_text_q_put(text_queue.put)

    asr.start_transcribing(mic.audio_queue, text_queue)

    # Probe D: count/log what FastProcessor puts into nlp_queue
    nlp_queue.put = diag.wrap_nlp_q_put(nlp_queue.put)

    fast_proc.start_processing(text_queue, nlp_queue, ui_queue)

    # Probe E: count/log what Qwen/FastProcessor puts into ui_queue
    ui_queue.put = diag.wrap_ui_q_put(ui_queue.put)

    deep_proc.start_processing(nlp_queue, ui_queue)

    print("[NLP] All sub-threads running — listening for speech…")
    print("[DIAG] Boundary probes active — heartbeat every 1s.")

    try:
        while not stop_event.is_set():
            # Diagnostic heartbeat (once per second, non-blocking)
            diag.heartbeat()

            try:
                msg = ui_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            msg_type = msg.get("type", "")

            if msg_type == "transcript_update":
                live_state.update_transcript(
                    msg.get("text", ""),
                    msg.get("is_partial", True),
                )

            elif msg_type == "nlp_update":
                # QwenExtractor._process_loop emits {"type": "nlp_update", "state": {...}}
                raw = msg.get("state", {})
                if not raw:
                    continue

                live_state.update_nlp(raw)
                if trace:
                    text_segment = raw.get("text_segment", "")
                    corr_id = msg.get("correlation_id") or diag._ids_by_text.get(text_segment.strip())
                    trace.record("qwen_output", correlation_id=corr_id,
                                 parser=msg.get("parser", "qwen"),
                                 text_segment=text_segment,
                                 speaker_activity=raw.get("speaker_activity", []),
                                 entities=raw.get("semantic_graph", {}).get("entities", []),
                                 relationships=raw.get("semantic_graph", {}).get("relationships", []))

                try:
                    runtime.process_nlp_update(json.dumps(raw))
                except Exception as exc:
                    logger.warning("Integration error: %s", exc)

    finally:
        mic.stop_listening()
        asr.stop_transcribing()
        fast_proc.stop_processing()
        deep_proc.stop_processing()
        print("[NLP] Thread shut down.")


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _shadow_text(frame, text: str, x: int, y: int, color, scale=_FS_SMALL, thick=_FT):
    cv2.putText(frame, text, (x + 1, y + 1), _FONT, scale, _C_SHADOW, thick + 1, _LT)
    cv2.putText(frame, text, (x, y),          _FONT, scale, color,     thick,     _LT)


def _draw_dashed_rect(img, pt1, pt2, color, thickness=2, dash_length=15):
    """Same logic as in the existing main.py — not modifying that file."""
    x1, y1 = pt1
    x2, y2 = pt2
    lines = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for start, end in lines:
        length = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
        dashes = max(1, int(length / dash_length))
        dx = (end[0] - start[0]) / dashes
        dy = (end[1] - start[1]) / dashes
        for i in range(0, dashes, 2):
            p1 = (int(start[0] + i * dx), int(start[1] + i * dy))
            p2_x = start[0] + (i + 1) * dx
            p2_y = start[1] + (i + 1) * dy
            if i + 1 >= dashes:
                p2_x, p2_y = end[0], end[1]
            cv2.line(img, p1, (int(p2_x), int(p2_y)), color, thickness, _LT)


def _clip_text_to_width(text: str, max_width: int, scale: float = _FS_LABEL, thickness: int = _FT) -> str:
    """Clips or shortens label text with ellipsis if it exceeds max_width in pixels."""
    return clip_text_to_width(text, max_width, scale=scale, thickness=thickness)


def _draw_visual_opportunity(
    frame,
    scene_state,
    concept_label: Optional[str] = None,
    asset_store: Optional[ConceptAssetStore] = None,
    anchor_target: Optional[str] = None,
    anchor_bbox: Optional[tuple] = None,
    show_box: bool = False,
) -> None:
    """
    Renders the active visual opportunity:
    - Real-time 3D polygonal model rendered directly on the frame with turntable rotation if available
    - Proportional 2D fallback image if only 2D is available
    - High-contrast concept label badge (and optional dashed framing border when show_box=True)
    """
    opp = getattr(scene_state, "visual_opportunity", None) if scene_state else None
    has_opp = opp is not None and getattr(opp, "available", False)

    # Target bounding box: spoken anchor overrides generic fallback; hand/pointer track live vision
    if anchor_target in ("desk", "head", "person"):
        _atype, _center, target_bbox, _pmode = VisualPlanner.resolve_anchor_position(
            anchor_target,
            scene_state=scene_state,
        )
        if scene_state is None and anchor_bbox is not None:
            target_bbox = anchor_bbox
    elif anchor_target == "pointer":
        opp_type_val = getattr(getattr(opp, "type", None), "value", getattr(opp, "type", None)) if has_opp else None
        if has_opp and opp_type_val == "pointing_target":
            target_bbox = opp.bbox
        elif anchor_bbox is not None:
            target_bbox = anchor_bbox
        elif has_opp:
            target_bbox = opp.bbox
        elif concept_label:
            target_bbox = (0.28, 0.18, 0.72, 0.78)
        else:
            return
    elif has_opp:
        target_bbox = opp.bbox
    elif anchor_bbox is not None and concept_label:
        target_bbox = anchor_bbox
    elif concept_label:
        target_bbox = (0.28, 0.18, 0.72, 0.78)
    else:
        return

    active_concept = concept_label or getattr(opp, "concept_label", None)
    if not active_concept:
        return

    # Fetch matching asset
    store = asset_store or _ASSET_STORE
    asset_started_ns = time.perf_counter_ns()
    asset = store.get_asset(active_concept)
    trace = getattr(_draw_visual_opportunity, "_trace", None)
    frame_id = getattr(_draw_visual_opportunity, "_frame_id", None)
    if trace:
        trace.record("asset_retrieval", started_ns=asset_started_ns,
                     concept=active_concept or "", frame_id=frame_id)

    model_3d = getattr(asset, "model_3d", None) if asset else None
    has_3d = model_3d is not None
    has_image = asset is not None and getattr(asset, "is_valid_image", False)
    has_content = has_3d or has_image

    if frame is None or frame.size == 0:
        return

    render_started_ns = time.perf_counter_ns()
    if has_3d:
        # 1. Render true 3D model in real time on the video frame with turntable animation
        current_t = time.monotonic()
        try:
            _3D_RENDERER.render(
                frame,
                model_3d,
                bbox=target_bbox,
                t=current_t,
            )
        except Exception as exc:
            logger.warning("3D render error for '%s': %s", active_concept, exc)
        # 2. Draw optional border and high-contrast concept badge (clamped safely to frame bounds)
        fh, fw = frame.shape[:2]
        x1 = max(0, min(fw - 1, int(round(target_bbox[0] * fw))))
        y1 = max(0, min(fh - 1, int(round(target_bbox[1] * fh))))
        x2 = max(x1 + 10, min(fw, int(round(target_bbox[2] * fw))))
        y2 = max(y1 + 10, min(fh, int(round(target_bbox[3] * fh))))
        if show_box:
            _draw_dashed_rect(frame, (x1, y1), (x2, y2), _C_BORDER, thickness=2, dash_length=15)
        display_concept = format_concept_label(active_concept)
        box_w = max(10, x2 - x1)
        clipped_label = clip_text_to_width(display_concept, max(30, box_w - 12), scale=_FS_LABEL, thickness=_FT)
        (tw, th), _ = cv2.getTextSize(clipped_label, _FONT, _FS_LABEL, _FT)
        badge_x1 = max(0, min(fw - 1, x1 + 6))
        badge_y1 = max(0, y1 - th - 8)
        badge_x2 = min(fw, badge_x1 + tw + 12)
        badge_y2 = max(badge_y1 + 1, y1)
        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (20, 20, 20), -1)
        badge_outline = _C_BORDER if show_box else (60, 60, 60)
        badge_text_color = _C_BORDER if show_box else (240, 240, 240)
        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), badge_outline, 1)
        text_y = max(th + 2, y1 - 4)
        cv2.putText(frame, clipped_label, (badge_x1 + 6, text_y), _FONT, _FS_LABEL, badge_text_color, _FT, _LT)
    elif has_content:
        render_box_and_asset(
            frame,
            bbox=target_bbox,
            concept_label=active_concept,
            asset=asset,
            show_box=show_box,
        )
    elif has_opp:
        render_box_and_asset(
            frame,
            bbox=target_bbox,
            concept_label=active_concept,
            asset=None,
            show_box=show_box,
        )

    if trace:
        trace.record("render", started_ns=render_started_ns, frame_id=frame_id)
        visual_id = getattr(_draw_visual_opportunity, "_active_visual_id", None)
        corr_id = trace._render_correlation_by_visual.get(visual_id)
        started_ns = trace.first_render_start(corr_id, visual_id) if has_content else None
        if started_ns is not None:
            trace.record("first_visual_render", correlation_id=corr_id, started_ns=started_ns,
                         visual_id=visual_id, concept=active_concept or "", frame_id=frame_id)


def _draw_integration_hud(
    frame,
    transcript,
    is_partial,
    intent,
    intent_conf,
    entities,
    plan,
    generation_error: Optional[str] = None,
) -> None:
    """
    Right-side HUD panel:
        NLP: transcript / intent / entities
        MULTIMODAL: action / concept / visual_id / anchor / confidence
    """
    h, w = frame.shape[:2]

    panel_w = 310
    panel_x = w - panel_w - 8
    panel_y = 10
    line_h  = _LH

    # Count lines
    transcript_lines = _wrap(transcript or "— (listening…)", 38)[:3]
    entity_lines     = min(len(entities), 3)
    error_lines      = _wrap("Error: " + generation_error, 38)[:2] if generation_error else []
    n_lines = (
        1               # NLP header
        + len(transcript_lines)
        + 2             # intent + entities header
        + entity_lines
        + 1             # spacer
        + 1             # MULTIMODAL header
        + 6             # action/concept/visual_id/anchor/conf/reason
        + len(error_lines)
    )
    panel_h = n_lines * line_h + 16

    # Semi-transparent dark background
    y0 = panel_y
    y1 = min(panel_y + panel_h, h)
    x0 = panel_x
    x1 = min(panel_x + panel_w, w)
    if y1 > y0 and x1 > x0:
        frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * 0.32).astype(frame.dtype)

    x = panel_x + 8
    y = panel_y + line_h

    # ── NLP ──
    _shadow_text(frame, "─── NLP ───────────────────", x, y, _C_NLP_PANEL, scale=_FS_LABEL)
    y += line_h

    partial_tag = " [partial]" if is_partial else ""
    display = (transcript + partial_tag).strip() if transcript else "— (listening…)"
    for line in _wrap(display, 38)[:3]:
        _shadow_text(frame, line, x, y, _C_TEXT, scale=_FS_SMALL)
        y += line_h

    # Intent
    intent_str = "Intent: %s" % intent
    if intent_conf > 0:
        intent_str += " (%.0f%%)" % (intent_conf * 100)
    _shadow_text(frame, intent_str, x, y, _C_NLP_PANEL)
    y += line_h

    # Entities
    if entities:
        _shadow_text(frame, "Entities:", x, y, _C_NLP_PANEL, scale=_FS_SMALL)
        y += line_h
        for ent in entities[:3]:
            name = ent.get("name", ent.get("id", "?"))
            cls  = ent.get("class", "")
            stat = ent.get("status", "")
            _shadow_text(frame, "  %s [%s] %s" % (name, cls, stat), x, y, _C_TEXT, scale=_FS_SMALL)
            y += line_h
    else:
        _shadow_text(frame, "Entities: —", x, y, _C_NLP_PANEL, scale=_FS_SMALL)
        y += line_h

    y += 4  # spacer

    # ── MULTIMODAL ──
    _shadow_text(frame, "─── MULTIMODAL ─────────────", x, y, _C_FUSION_PANEL, scale=_FS_LABEL)
    y += line_h

    if plan is None:
        _shadow_text(frame, "Waiting for first plan…", x, y, _C_NONE, scale=_FS_SMALL)
        return

    action_val   = plan.action.value if plan.action else "—"
    action_color = _C_ACTION if plan.action not in (ActionType.NONE, None) else _C_NONE
    _shadow_text(frame, "Action:     %s" % action_val, x, y, action_color)
    y += line_h

    _shadow_text(frame, "Concept:    %s" % (plan.concept or "—"), x, y, _C_FUSION_PANEL)
    y += line_h

    _shadow_text(frame, "Visual ID:  %s" % (plan.visual_id or "—"), x, y, _C_FUSION_PANEL)
    y += line_h

    anchor_val = "—"
    if plan.spatial:
        anchor_val = plan.spatial.anchor_type.value if plan.spatial.anchor_type else "—"
    _shadow_text(frame, "Anchor:     %s" % anchor_val, x, y, _C_FUSION_PANEL)
    y += line_h

    conf_val = "—"
    if plan.confidence:
        conf_val = "%.0f%%" % (plan.confidence.overall * 100)
    _shadow_text(frame, "Confidence: %s" % conf_val, x, y, _C_FUSION_PANEL)
    y += line_h

    reason = (plan.reason or "")[:40]
    _shadow_text(frame, "Reason: %s" % reason, x, y, _C_NONE, scale=_FS_SMALL)
    if generation_error:
        y += line_h
        for line in _wrap("Error: " + generation_error, 38)[:2]:
            _shadow_text(frame, line, x, y, (80, 100, 255), scale=_FS_SMALL)
            y += line_h


def _wrap(text: str, width: int) -> list:
    """Word-wrap text to lines of at most `width` characters."""
    words = text.split()
    lines = []
    cur = ""
    for word in words:
        if len(cur) + len(word) + 1 > width:
            lines.append(cur.strip())
            cur = word
        else:
            cur += " " + word
    if cur:
        lines.append(cur.strip())
    return lines if lines else [""]


# ---------------------------------------------------------------------------
# Main run loop
# ---------------------------------------------------------------------------

def run(
    device: int = 0,
    backend_str: str = "dshow",
    mic_device: int = DEFAULT_MIC_DEVICE_INDEX,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    timeout: float = 0.0,
    show_hud: bool = False,
) -> int:

    backend_map = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
    backend_flag = backend_map.get(backend_str.lower(), cv2.CAP_DSHOW)

    # ── 1. Open camera ────────────────────────────────────────────
    cam = Camera(device_index=device, backend=backend_flag)
    try:
        cam.open()
    except CameraError as exc:
        print("[VISION] Camera error: %s" % exc)
        return 1

    reader = AsyncCameraReader(cam)
    reader.start()

    # ── 2. Vision perception pipeline ────────────────────────────
    pipeline: Optional[SceneBuilder] = None
    try:
        pipeline = SceneBuilder(yolo_interval_ms=100.0)
        pipeline.open()
        print("[VISION] SceneBuilder ready.")
    except Exception as exc:
        print("[VISION] Warning: perception failed to init (%s). Running without." % exc)

    # ── 3. Integration runtime ────────────────────────────────────
    trace = _LatencyTrace(_ROOT / "latency_trace.jsonl")
    live_state = LiveState(diagnostic_sink=trace.record)
    print("[LATENCY] Writing monotonic stage records to %s" % trace.path)

    perc_lock = threading.Lock()
    pipeline_op_lock = threading.Lock()
    perc_event = threading.Event()
    latest_perc_frame: list = [None]
    shared_scene: list = [None]

    def _on_plan_emitted(plan):
        if plan.visual_id:
            trace._render_correlation_by_visual[plan.visual_id] = trace.current_id
        trace.record("visualplan_emitted", request_id=getattr(plan, "event_id", None),
                     action=getattr(getattr(plan, "action", None), "value", None),
                     concept=getattr(plan, "concept", None), visual_id=getattr(plan, "visual_id", None))
        with perc_lock:
            cur_scene = shared_scene[0]
        live_state.update_plan(plan, correlation_id=trace.current_id, scene_state=cur_scene)

        with live_state._lock:
            failed_create = plan.action == ActionType.CREATE and bool(live_state.generation_error)
        if failed_create and plan.visual_id:
            runtime.engine.visual_state.remove_visual(plan.visual_id)

        if pipeline is not None and hasattr(pipeline, "opportunity_detector"):
            if failed_create:
                return
            anchor_target = live_state._extract_anchor_target(plan)
            preserve_anchor = bool(
                plan.action == ActionType.MOVE
                and plan.spatial is not None
                and (plan.spatial.anchored or anchor_target is not None)
                and anchor_target != "auto"
            )
            with pipeline_op_lock:
                det = pipeline.opportunity_detector
                if plan.action == ActionType.REMOVE or anchor_target == "auto":
                    det.set_placement_mode("FREE_SPACE")
                    det.reset_placement()
                elif anchor_target == "hand" or (
                    plan.spatial is not None and plan.spatial.anchor_type == AnchorType.HAND
                ):
                    det.set_placement_mode("ON_HAND")
                elif anchor_target in ("desk", "head", "person"):
                    det.set_placement_mode("FREE_SPACE")
                elif anchor_target == "pointer" or (
                    plan.spatial is not None and plan.spatial.anchor_type == AnchorType.POINTING
                ):
                    det.set_placement_mode("FREE_SPACE")
                elif plan.action == ActionType.MOVE and not preserve_anchor:
                    det.set_placement_mode("FREE_SPACE")
                    det.reset_placement()

    _draw_visual_opportunity._trace = trace
    runtime = MultimodalRuntime(on_plan_emitted=_on_plan_emitted)
    print("[INTEGRATION] MultimodalRuntime ready.")

    # ── 4. NLP pipeline in background thread ─────────────────────
    stop_event = threading.Event()
    nlp_t = threading.Thread(
        target=_nlp_thread,
        args=(mic_device, model_name, runtime, live_state, stop_event, trace),
        daemon=True,
        name="nlp-pipeline",
    )
    nlp_t.start()

    print()
    print("=" * 60)
    print("  Magic Mirror — NLP + Vision Integration Demo")
    print("=" * 60)
    print("  Speak naturally into the microphone.")
    print("  Example: 'Imagine a dog on my hand'")
    print("  Then:    'Move it there' (while pointing)")
    print("  Press Q / ESC to quit.")
    print("=" * 60)

    # ── 4b. Background async perception worker (decouples display FPS from YOLO/MediaPipe) ──
    def _perception_worker() -> None:
        while not stop_event.is_set():
            if not perc_event.wait(timeout=0.05):
                continue
            perc_event.clear()
            if stop_event.is_set():
                break
            with perc_lock:
                pf = latest_perc_frame[0]
                latest_perc_frame[0] = None
            if pf is None or pipeline is None:
                continue
            try:
                vision_started_ns = time.perf_counter_ns()
                with pipeline_op_lock:
                    result, *_ = pipeline.process(pf)
                trace.record("vision_frame_complete", started_ns=vision_started_ns,
                             frame_id=pf.frame_id)
                with perc_lock:
                    shared_scene[0] = result
                if result is not None:
                    VisualPlanner.register_scene_state(result)
                    runtime.process_vision_update(result)
            except Exception as exc:
                logger.warning("Perception error: %s", exc)

    perc_t: Optional[threading.Thread] = None
    if pipeline is not None:
        perc_t = threading.Thread(target=_perception_worker, daemon=True, name="perception-worker")
        perc_t.start()

    # ── 5. Display loop ───────────────────────────────────────────
    last_scene = None
    invisible_streak = 0
    cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
    start_time = time.monotonic()

    try:
        while True:
            if timeout > 0.0 and (time.monotonic() - start_time) >= timeout:
                break

            camera_wait_started_ns = time.perf_counter_ns()
            frame_data = reader.read_latest(timeout=0.03)
            if frame_data is None:
                # Keep pumping Win32 HighGUI event queue during camera stalls
                try:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                except cv2.error:
                    pass
                continue
            trace.record("camera_consumer_wait", started_ns=camera_wait_started_ns,
                         frame_id=frame_data.frame_id)
            trace.record("camera_frame_received", frame_id=frame_data.frame_id,
                         capture_timestamp=frame_data.capture_timestamp)

            cv2.flip(frame_data.image, 1, dst=frame_data.image)

            if pipeline is not None:
                from src.camera.capture import CapturedFrame
                with perc_lock:
                    latest_perc_frame[0] = CapturedFrame(
                        frame_id=frame_data.frame_id,
                        capture_timestamp=frame_data.capture_timestamp,
                        image=frame_data.image.copy(),
                    )
                    last_scene = shared_scene[0]
                perc_event.set()

            # Snapshot state (including active concept)
            transcript, is_partial, intent, intent_conf, entities, plan, active_concept = live_state.snapshot()
            with live_state._lock:
                gen_error = live_state.generation_error
                active_anchor_target = live_state.active_anchor_target
                active_anchor_bbox = live_state.active_anchor_bbox
            _draw_visual_opportunity._frame_id = frame_data.frame_id
            _draw_visual_opportunity._active_visual_id = plan.visual_id if plan else None

            # Existing yellow VisualOpportunity rectangle with active concept label
            render_started_ns = time.perf_counter_ns()
            try:
                _draw_visual_opportunity(
                    frame_data.image,
                    last_scene,
                    concept_label=active_concept,
                    asset_store=_ASSET_STORE,
                    anchor_target=active_anchor_target,
                    anchor_bbox=active_anchor_bbox,
                )
            except Exception as exc:
                logger.warning("Visual opportunity draw error: %s", exc)

            # Integration HUD (hidden by default for clean view; enabled with --show-hud / --debug)
            if show_hud:
                try:
                    _draw_integration_hud(
                        frame_data.image,
                        transcript, is_partial,
                        intent, intent_conf,
                        entities, plan,
                        generation_error=gen_error,
                    )
                except Exception as exc:
                    logger.warning("HUD draw error: %s", exc)
            elif gen_error:
                _shadow_text(
                    frame_data.image,
                    f"Unavailable: {gen_error[:72]}",
                    12,
                    28,
                    (80, 100, 255),
                    scale=_FS_SMALL,
                )

            try:
                cv2.imshow(_WINDOW, frame_data.image)
            except cv2.error as exc:
                logger.warning("cv2.imshow warning: %s", exc)
            trace.record("frame_ready_for_display", started_ns=render_started_ns,
                         frame_id=frame_data.frame_id)

            try:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    invisible_streak += 1
                    if invisible_streak >= 10:
                        break
                else:
                    invisible_streak = 0
            except cv2.error:
                invisible_streak += 1
                if invisible_streak >= 10:
                    break

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except cv2.error as exc:
        logger.error("OpenCV error: %s", exc)
        return 1
    finally:
        stop_event.set()
        perc_event.set()
        if perc_t is not None:
            perc_t.join(timeout=2.0)
        if pipeline is not None:
            pipeline.close()
        _GEN_ENGINE.shutdown(wait=False)
        reader.stop()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        trace.close()
        print("Demo shutdown complete.")

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Magic Mirror — NLP + Vision Integration Live Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--device",     type=int,   default=0,
                   help="Camera device index")
    p.add_argument("--backend",    choices=["dshow", "msmf", "any"], default="dshow")
    p.add_argument("--mic-device", type=int,   default=DEFAULT_MIC_DEVICE_INDEX,
                   dest="mic_device", help="Microphone device index")
    p.add_argument("--model",      type=str,   default=DEFAULT_OLLAMA_MODEL,
                   help="Ollama model name for QwenExtractor")
    p.add_argument("--timeout",    type=float, default=0.0,
                   help="Auto-quit after N seconds (0=forever)")
    p.add_argument("--show-hud", "--debug", action="store_true", default=False,
                   dest="show_hud",
                   help="Show integration HUD panel on video overlay (default: clean view)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    sys.exit(run(
        device=args.device,
        backend_str=args.backend,
        mic_device=args.mic_device,
        model_name=args.model,
        timeout=args.timeout,
        show_hud=args.show_hud,
    ))
