"""
integration/web/session.py — LiveMirrorSession orchestrating the real Magic Mirror
pipeline (Camera, SceneBuilder, Whisper/FastProcessor/Qwen, MultimodalRuntime,
GenerationEngine/SoftwareRenderer3D) for HTTP/MJPEG/SSE streaming.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import math
import queue
import re
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure subproject import paths are available regardless of PYTHONPATH
_ROOT = Path(__file__).resolve().parents[2]
_VIS_SRC = _ROOT / "MagicMirror_Visualisation"
_NLP_SANDBOX = _ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"
_NLP_PARENT = _ROOT / "magic_mirror_nlp" / "nlp"

for _p in (str(_ROOT), str(_VIS_SRC), str(_NLP_SANDBOX), str(_NLP_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import integration_live_demo as _demo
from integration_live_demo import LiveState, _draw_visual_opportunity
from integration.generation import GenerationEngine
from integration.multimodal_fusion.schemas import (
    ActionType,
    AnchorInfo,
    AnchorType,
    Gesture as FusionGesture,
    NormalizedVisionEvent,
    SpatialInfo,
    VisualOpportunityType as FusionVisualOpportunityType,
    VisualPlan,
)
from integration.runtime.multimodal_runtime import MultimodalRuntime
from src.camera.capture import AsyncCameraReader, Camera, CapturedFrame
from src.perception.assets import ConceptAssetStore
from src.perception.models import (
    ActivityState,
    Gesture as VisionGesture,
    SceneState,
    VisualOpportunity,
    VisualOpportunityState,
    VisualOpportunityType as VisionVisualOpportunityType,
)
from src.perception.scene import SceneBuilder
from config import (
    DEFAULT_MIC_DEVICE_INDEX,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL,
)
from extraction.fast_processor import FastProcessor

logger = logging.getLogger(__name__)

_MAX_CONCEPT_LEN = 120
_MAX_COMMAND_LEN = 500


def _clamp_norm(val: Any) -> float:
    if isinstance(val, bool):
        raise ValueError("Coordinate must be a finite number, not boolean")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("Coordinate must be finite")
    return max(0.05, min(0.95, f))


def _slugify_concept(concept: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", concept.strip().lower()).strip("_")
    return slug or "concept"


class _DisplayOpportunitySmoother:
    """Display-rate exponential smoother for VisualOpportunity bounding boxes.

    Runs at video/render cadence (~30 Hz) on top of 10-15 Hz perception outputs,
    eliminating deadband stair-stepping and 100 ms teleportation while preserving
    immediate snapping for UI pins, explicit test injections, and transitions
    from unavailable.
    """

    def __init__(self, tau: float = 0.055) -> None:
        self._tau = float(tau)
        self.smoothed_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_ts: Optional[float] = None
        self.last_override_key: Optional[Tuple[str, Tuple[float, float]]] = None

    def reset(self) -> None:
        self.smoothed_bbox = None
        self.last_ts = None
        self.last_override_key = None

    def smooth(
        self,
        opp: Optional[VisualOpportunity],
        *,
        capture_timestamp: Optional[float] = None,
        override_key: Optional[Tuple[str, Tuple[float, float]]] = None,
        force_snap: bool = False,
    ) -> Optional[VisualOpportunity]:
        if opp is None or not opp.available or opp.bbox is None:
            self.reset()
            self.last_override_key = override_key
            return opp

        if (
            capture_timestamp is not None
            and isinstance(capture_timestamp, (int, float))
            and math.isfinite(capture_timestamp)
        ):
            cand_ts = float(capture_timestamp)
            if self.last_ts is None or cand_ts > self.last_ts:
                ts = cand_ts
            else:
                ts = time.monotonic()
        else:
            ts = time.monotonic()

        target_bbox = (
            float(opp.bbox[0]),
            float(opp.bbox[1]),
            float(opp.bbox[2]),
            float(opp.bbox[3]),
        )

        if override_key is not None:
            self.smoothed_bbox = target_bbox
            self.last_ts = ts
            self.last_override_key = override_key
            return opp

        snap = force_snap or (self.smoothed_bbox is None) or (self.last_override_key is not None)
        if snap:
            self.smoothed_bbox = target_bbox
            self.last_ts = ts
            self.last_override_key = None
            return opp

        dt = max(0.0, min(0.1, ts - self.last_ts)) if self.last_ts is not None else 0.0
        alpha = 1.0 - math.exp(-dt / self._tau) if dt > 0.0 else 0.35

        prev = self.smoothed_bbox
        assert prev is not None
        sx1 = prev[0] + alpha * (target_bbox[0] - prev[0])
        sy1 = prev[1] + alpha * (target_bbox[1] - prev[1])
        sx2 = prev[2] + alpha * (target_bbox[2] - prev[2])
        sy2 = prev[3] + alpha * (target_bbox[3] - prev[3])
        smoothed = (sx1, sy1, sx2, sy2)

        self.smoothed_bbox = smoothed
        self.last_ts = ts
        self.last_override_key = None

        center = ((sx1 + sx2) * 0.5, (sy1 + sy2) * 0.5)
        width = sx2 - sx1
        height = sy2 - sy1
        return dataclasses.replace(
            opp,
            bbox=smoothed,
            center=center,
            width=width,
            height=height,
        )


class LiveMirrorSession:
    """Thread-safe lifecycle owner for the Magic Mirror web streaming session."""

    def __init__(
        self,
        *,
        device: int = 0,
        backend_str: str = "dshow",
        mic_device: int = DEFAULT_MIC_DEVICE_INDEX,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        auto_start_hardware: bool = True,
        camera_factory: Optional[Callable[[int, int], Any]] = None,
        reader_factory: Optional[Callable[[Any], Any]] = None,
        scene_builder_factory: Optional[Callable[[], Any]] = None,
        nlp_starter: Optional[Callable[["LiveMirrorSession"], None]] = None,
        asset_store: Optional[ConceptAssetStore] = None,
        generation_engine: Optional[GenerationEngine] = None,
        qwen_extractor: Optional[Any] = None,
        fast_processor: Optional[FastProcessor] = None,
    ) -> None:
        self.device = int(device)
        self.backend_str = str(backend_str)
        self.mic_device = int(mic_device)
        self.model_name = str(model_name)
        self.auto_start_hardware = bool(auto_start_hardware)

        self._camera_factory = camera_factory
        self._reader_factory = reader_factory
        self._scene_builder_factory = scene_builder_factory
        self._nlp_starter = nlp_starter
        self._injected_qwen = qwen_extractor

        # Own per-session ConceptAssetStore and GenerationEngine when neither is injected
        if asset_store is not None:
            self.asset_store: ConceptAssetStore = asset_store
        elif generation_engine is not None and getattr(generation_engine, "asset_store", None) is not None:
            self.asset_store = generation_engine.asset_store
        else:
            self.asset_store = ConceptAssetStore(asset_dir=_ROOT / "assets")

        if generation_engine is not None:
            self.gen_engine: GenerationEngine = generation_engine
        else:
            cat_db = _ROOT / "assets" / "catalogue.db"
            self.gen_engine = GenerationEngine(
                asset_store=self.asset_store,
                asset_dir=_ROOT / "assets",
                catalogue_db=cat_db if cat_db.is_file() else None,
            )

        # Locks & lifecycle events (strict acyclic hierarchy:
        # _camera_lifecycle_lock -> _runtime_lock -> _state_lock -> _render_lock -> _frame_cond;
        # leaf locks: _perc_lock, _pipeline_lock, _sub_lock; standalone _render_cond)
        self._camera_lifecycle_lock = threading.Lock()
        self._runtime_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._render_lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._render_cond = threading.Condition()
        self._perc_lock = threading.Lock()
        self._pipeline_lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._started = False
        self._stopped = False

        # Audio mute gate
        self._mic_muted = threading.Event()
        self._camera_enabled = True
        self._mic_enabled = True
        self._startup_error: Optional[str] = None

        # NLP queues & components
        self.text_queue: queue.Queue = queue.Queue()
        self.nlp_queue: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()
        self.fast_proc: FastProcessor = fast_processor or FastProcessor()
        self.mic: Optional[Any] = None
        self.asr: Optional[Any] = None
        self.deep_proc: Optional[Any] = qwen_extractor

        # Camera & Perception components
        self.camera: Optional[Any] = None
        self.reader: Optional[Any] = None
        self.pipeline: Optional[Any] = None
        self._pipeline_sig_target: Optional[Any] = None
        self._pipeline_accepts_concept_label: bool = False

        # Worker threads
        self._video_thread: Optional[threading.Thread] = None
        self._render_thread: Optional[threading.Thread] = None
        self._perc_thread: Optional[threading.Thread] = None
        self._ui_thread: Optional[threading.Thread] = None
        self._perc_event = threading.Event()
        self._latest_perc_frame: Optional[CapturedFrame] = None
        self._shared_scene: Optional[SceneState] = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_raw_timestamp: Optional[float] = None
        self._last_raw_seq: int = 0
        self._last_frame_id: int = 0
        self._raw_frame_seq: int = 0
        self._published_raw_seq: int = 0

        # Non-blocking render slot & MJPEG frame buffer
        self._pending_render: Optional[Tuple[int, np.ndarray, float]] = None
        self._latest_rendered_bgr: Optional[np.ndarray] = None
        self._latest_rendered_seq: int = 0
        self._latest_jpeg_seq: int = 0
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._opp_smoother = _DisplayOpportunitySmoother()
        self._smoother_force_snap: bool = False

        # SSE subscribers & MJPEG client tracking
        self._subscribers: List[queue.Queue] = []
        self._mjpeg_clients: int = 0

        # Anchor override & snapshot state
        self._anchor_override: Optional[Tuple[str, Tuple[float, float]]] = None
        self._pointing_spot: Tuple[float, float] = (0.68, 0.44)
        self._vision_seq: int = 0
        self._last_vision_emit: float = 0.0
        self._last_vision_signature: Optional[Tuple[Any, ...]] = None
        self._last_vision_state_sig: Optional[Tuple[Any, ...]] = None
        self._pending_pipeline_meta: Optional[Tuple[str, str, str]] = None

        self._transcript_state: Dict[str, Any] = {
            "text": "",
            "is_partial": False,
            "source": "whisper",
            "timestamp": time.time(),
        }
        self._nlp_state: Dict[str, Any] = {
            "intent": "—",
            "confidence": 0.0,
            "entities": [],
            "coreference_resolutions": [],
            "parser": "none",
        }
        self._vision_state: Dict[str, Any] = {
            "seq": 0,
            "frame_id": 0,
            "left_hand_gesture": "none",
            "right_hand_gesture": "none",
            "anchor_mode": "auto",
            "anchor_locked": False,
            "pointing_spot": [self._pointing_spot[0], self._pointing_spot[1]],
            "visual_opportunity": {
                "available": False,
                "type": None,
                "bbox": None,
                "center": None,
                "region_label": None,
            },
        }
        self._hardware_state: Dict[str, Any] = {
            "camera_active": True,
            "camera_label": f"Live Camera (Device {self.device})",
            "mic_active": True,
            "mic_label": f"Whisper Continuous Mic (Device {self.mic_device})",
        }
        self._timeline: Deque[Dict[str, Any]] = deque(maxlen=50)

        # Integration core
        self.live_state = LiveState(
            generation_engine=self.gen_engine,
            on_state_change=self._on_live_state_change,
        )
        self.runtime = MultimodalRuntime(on_plan_emitted=self._on_plan_emitted)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def is_stopped(self) -> bool:
        return self._stopped or self._stop_event.is_set()

    def start(self) -> None:
        if self._started:
            return
        self._stop_event.clear()
        self._stopped = False

        try:
            self._start_camera_pipeline()
            self._start_perception_pipeline()
            self._start_nlp_pipeline()
            self._start_worker_threads()
            self._started = True
        except Exception as exc:
            self._startup_error = str(exc)
            self.stop()
            raise

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop_event.set()
        with self._perc_lock:
            self._perc_event.set()

        # Wake render thread and all MJPEG/SSE stream handlers immediately
        with self._render_cond:
            self._pending_render = None
            self._render_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()
        with self._sub_lock:
            for q in list(self._subscribers):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        q.put_nowait(None)
                    except queue.Full:
                        pass

        # Join worker threads
        for t in (self._video_thread, self._render_thread, self._perc_thread, self._ui_thread):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2.0)

        # Stop NLP components
        if self.mic is not None:
            try:
                self.mic.stop_listening()
            except Exception as exc:
                logger.debug("Mic stop error: %s", exc)
        if self.asr is not None:
            try:
                self.asr.stop_transcribing()
            except Exception as exc:
                logger.debug("ASR stop error: %s", exc)
        if self.fast_proc is not None and getattr(self.fast_proc, "is_running", False):
            try:
                self.fast_proc.stop_processing()
            except Exception as exc:
                logger.debug("FastProcessor stop error: %s", exc)
        if self.deep_proc is not None and getattr(self.deep_proc, "is_running", False):
            try:
                self.deep_proc.stop_processing()
            except Exception as exc:
                logger.debug("QwenExtractor stop error: %s", exc)

        # Stop perception & camera
        if self.pipeline is not None:
            try:
                self.pipeline.close()
            except Exception as exc:
                logger.debug("SceneBuilder close error: %s", exc)
            self.pipeline = None

        if self.reader is not None:
            try:
                self.reader.stop()
            except Exception as exc:
                logger.debug("Camera reader stop error: %s", exc)
            self.reader = None
        elif self.camera is not None:
            try:
                self.camera.release()
            except Exception as exc:
                logger.debug("Camera release error: %s", exc)
            self.camera = None

        # Shut down per-session GenerationEngine worker pools (never _demo._GEN_ENGINE)
        if self.gen_engine is not None and self.gen_engine is not getattr(_demo, "_GEN_ENGINE", None):
            try:
                self.gen_engine.shutdown(wait=False)
            except Exception as exc:
                logger.debug("GenerationEngine shutdown error: %s", exc)

    def _open_camera_and_reader(self) -> None:
        backend_map = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
        backend_flag = backend_map.get(self.backend_str.lower(), cv2.CAP_DSHOW)

        if self._camera_factory is not None:
            cam = self._camera_factory(self.device, backend_flag)
        elif self.auto_start_hardware:
            cam = Camera(device_index=self.device, backend=backend_flag)
        else:
            return

        if hasattr(cam, "open"):
            cam.open()
        self.camera = cam

        if self._reader_factory is not None:
            reader = self._reader_factory(cam)
        else:
            reader = AsyncCameraReader(cam)
        if hasattr(reader, "start"):
            reader.start()
        self.reader = reader

    def _start_camera_pipeline(self) -> None:
        if self._camera_factory is None and not self.auto_start_hardware:
            with self._state_lock:
                self._camera_enabled = False
                self._hardware_state["camera_active"] = False
                self._hardware_state["camera_label"] = "Camera Ready (Test Mode)"
            return
        self._open_camera_and_reader()

    def _start_perception_pipeline(self) -> None:
        if self._scene_builder_factory is not None:
            try:
                self.pipeline = self._scene_builder_factory()
                if hasattr(self.pipeline, "open"):
                    self.pipeline.open()
            except Exception as exc:
                logger.warning("SceneBuilder factory failed to init (%s). Running without perception.", exc)
                self.pipeline = None
            return
        if not self.auto_start_hardware:
            self.pipeline = None
            return
        try:
            pipeline = SceneBuilder(yolo_interval_ms=100.0)
            pipeline.open()
            self.pipeline = pipeline
        except Exception as exc:
            logger.warning("SceneBuilder failed to init (%s). Running without perception.", exc)
            self.pipeline = None

    def _wrap_audio_queue_with_mute_gate(self, audio_q: queue.Queue) -> None:
        orig_put = audio_q.put

        def _gated_put(item, *args, **kwargs):
            if self._mic_muted.is_set():
                return None
            return orig_put(item, *args, **kwargs)

        audio_q.put = _gated_put  # type: ignore[method-assign]

    def _start_nlp_pipeline(self) -> None:
        if self._nlp_starter is not None:
            self._nlp_starter(self)
            return

        if not self.auto_start_hardware:
            with self._state_lock:
                self._mic_enabled = False
                self._hardware_state["mic_active"] = False
                self._hardware_state["mic_label"] = "Whisper Mic (Test Mode)"
            if self.deep_proc is not None and hasattr(self.deep_proc, "start_processing"):
                self.deep_proc.start_processing(self.nlp_queue, self.ui_queue)
            return

        mic = None
        asr = None
        try:
            from audio.microphone import MicrophoneInput
            from asr.whisper_transcriber import WhisperTranscriber

            mic = MicrophoneInput(device_index=self.mic_device)
            self._wrap_audio_queue_with_mute_gate(mic.audio_queue)

            asr = WhisperTranscriber(
                model_size=DEFAULT_WHISPER_MODEL,
                device=DEFAULT_WHISPER_DEVICE,
                compute_type=DEFAULT_WHISPER_COMPUTE_TYPE,
                device_index=self.mic_device,
            )

            mic.start_listening()
            asr.start_transcribing(mic.audio_queue, self.text_queue)
            self.mic = mic
            self.asr = asr
        except Exception as exc:
            logger.warning("Microphone/Whisper failed to init (%s). Running without voice capture.", exc)
            if mic is not None:
                try:
                    mic.stop_listening()
                except Exception:
                    pass
            self.mic = None
            self.asr = None
            with self._state_lock:
                self._mic_enabled = False
                self._hardware_state["mic_active"] = False
                self._hardware_state["mic_label"] = "Microphone Unavailable"

        try:
            from extraction.qwen_extractor import QwenExtractor

            self.deep_proc = self._injected_qwen or QwenExtractor(model_name=self.model_name)
            if hasattr(self.deep_proc, "warmup"):
                threading.Thread(
                    target=self.deep_proc.warmup,
                    daemon=True,
                    name="mirror-qwen-warmup",
                ).start()

            self.fast_proc.start_processing(self.text_queue, self.nlp_queue, self.ui_queue)
            self.deep_proc.start_processing(self.nlp_queue, self.ui_queue)
        except Exception as exc:
            logger.warning("NLP processor pipeline failed to init (%s).", exc)

    def _start_worker_threads(self) -> None:
        self._ui_thread = threading.Thread(
            target=self._ui_consumer_loop,
            daemon=True,
            name="mirror-ui-consumer",
        )
        self._ui_thread.start()

        if self.pipeline is not None:
            self._perc_thread = threading.Thread(
                target=self._perception_loop,
                daemon=True,
                name="mirror-perception",
            )
            self._perc_thread.start()

        if self.reader is not None:
            self._render_thread = threading.Thread(
                target=self._render_thread_loop,
                daemon=True,
                name="mirror-render",
            )
            self._render_thread.start()
            self._video_thread = threading.Thread(
                target=self._video_loop,
                daemon=True,
                name="mirror-video",
            )
            self._video_thread.start()

    # ------------------------------------------------------------------
    # Event Subscription & Broadcasting
    # ------------------------------------------------------------------

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=128)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._sub_lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def register_mjpeg_client(self) -> None:
        with self._sub_lock:
            self._mjpeg_clients += 1

    def unregister_mjpeg_client(self) -> None:
        with self._sub_lock:
            self._mjpeg_clients = max(0, self._mjpeg_clients - 1)

    def _broadcast(self, event_name: str, payload: Dict[str, Any]) -> None:
        data_str = json.dumps(payload, separators=(",", ":"), default=str)
        item = (event_name, data_str)
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass

    # ------------------------------------------------------------------
    # Frame / Perception / Anchor Override Pipeline
    # ------------------------------------------------------------------

    def _build_pinned_opportunity(
        self,
        mode: str,
        center: Tuple[float, float],
        concept_label: Optional[str],
    ) -> VisualOpportunity:
        cx = _clamp_norm(center[0])
        cy = _clamp_norm(center[1])
        if mode == "pointing":
            vo_type = VisionVisualOpportunityType.POINTING_TARGET
            w, h = 0.22, 0.20
            region_label = "PINNED_POINTING"
            source = "ui_pointing"
            reason = "User pinned pointing target"
        else:
            vo_type = VisionVisualOpportunityType.BACKGROUND
            w, h = 0.30, 0.27
            region_label = "ON_DESK"
            source = "ui_desk"
            reason = "User pinned desk anchor"

        x1 = max(0.0, cx - w / 2.0)
        y1 = max(0.0, cy - h / 2.0)
        x2 = min(1.0, cx + w / 2.0)
        y2 = min(1.0, cy + h / 2.0)
        bbox = (x1, y1, x2, y2)

        return VisualOpportunity(
            state=VisualOpportunityState.AVAILABLE,
            type=vo_type,
            available=True,
            bbox=bbox,
            center=(cx, cy),
            width=x2 - x1,
            height=y2 - y1,
            score=1.0,
            source=source,
            reason=reason,
            region_label=region_label,
            detector_ms=0.0,
            anchor_locked=True,
            anchor_hand=None,
            anchor_type=vo_type,
            anchor_confidence=1.0,
            anchor_timestamp=time.monotonic(),
            concept_label=concept_label,
        )

    def _apply_anchor_override(
        self,
        scene_state: Optional[SceneState],
        active_concept: Optional[str] = None,
    ) -> Optional[SceneState]:
        with self._state_lock:
            override = self._anchor_override
            frame_id = self._last_frame_id

        if override is None:
            return scene_state

        mode, center = override
        opp_concept = active_concept
        if opp_concept is None and scene_state is not None and scene_state.visual_opportunity is not None:
            opp_concept = scene_state.visual_opportunity.concept_label

        pinned_opp = self._build_pinned_opportunity(mode, center, opp_concept)

        if scene_state is None:
            right_g = VisionGesture.POINTING if mode == "pointing" else VisionGesture.NONE
            return SceneState(
                frame_id=frame_id,
                timestamp=time.monotonic(),
                human_perception=None,
                activity=ActivityState(
                    left_hand_gesture=VisionGesture.NONE,
                    right_hand_gesture=right_g,
                    motion="none",
                ),
                visual_opportunity=pinned_opp,
            )

        return dataclasses.replace(scene_state, visual_opportunity=pinned_opp)

    @staticmethod
    def _opp_to_anchor_mode(opp: Optional[VisualOpportunity]) -> str:
        if opp is None or not opp.available:
            return "auto"
        if opp.type == VisionVisualOpportunityType.ON_HAND:
            return "hand"
        if opp.type == VisionVisualOpportunityType.POINTING_TARGET:
            return "pointing"
        return "auto"

    def _update_vision_snapshot_from_scene(self, scene_state: Optional[SceneState], *, force_emit: bool = False) -> None:
        if scene_state is None:
            return

        left_g = "none"
        right_g = "none"
        if scene_state.activity is not None:
            left_g = scene_state.activity.left_hand_gesture.value
            right_g = scene_state.activity.right_hand_gesture.value

        opp = scene_state.visual_opportunity
        opp_dict = {
            "available": bool(opp.available) if opp else False,
            "type": opp.type.value if (opp and opp.type) else None,
            "bbox": [float(v) for v in opp.bbox] if (opp and opp.bbox) else None,
            "center": [float(v) for v in opp.center] if (opp and opp.center) else None,
            "region_label": opp.region_label if opp else None,
        }

        placement_mode = "FREE_SPACE"
        if self.pipeline is not None and hasattr(self.pipeline, "opportunity_detector"):
            with self._pipeline_lock:
                placement_mode = getattr(self.pipeline.opportunity_detector, "placement_mode", "FREE_SPACE")

        with self._state_lock:
            if self._anchor_override is not None:
                anchor_mode = self._anchor_override[0]
                anchor_locked = True
                if anchor_mode == "pointing":
                    self._pointing_spot = self._anchor_override[1]
            else:
                anchor_mode = self._opp_to_anchor_mode(opp)
                if placement_mode == "ON_HAND" and (
                    opp is None or opp.type != VisionVisualOpportunityType.POINTING_TARGET
                ):
                    anchor_mode = "hand"
                anchor_locked = bool(opp.anchor_locked) if opp else False
                if (
                    opp is not None
                    and opp.available
                    and opp.type == VisionVisualOpportunityType.POINTING_TARGET
                    and opp.center is not None
                ):
                    self._pointing_spot = (float(opp.center[0]), float(opp.center[1]))

            self._vision_seq += 1
            vision_payload = {
                "seq": self._vision_seq,
                "frame_id": int(scene_state.frame_id),
                "left_hand_gesture": left_g,
                "right_hand_gesture": right_g,
                "anchor_mode": anchor_mode,
                "anchor_locked": anchor_locked,
                "pointing_spot": [float(self._pointing_spot[0]), float(self._pointing_spot[1])],
                "visual_opportunity": opp_dict,
            }
            self._vision_state = vision_payload

            state_sig = (
                left_g,
                right_g,
                anchor_mode,
                anchor_locked,
                opp_dict["available"],
                opp_dict["type"],
                opp_dict["region_label"],
            )
            bbox_sig = tuple(round(float(v), 3) for v in opp_dict["bbox"]) if opp_dict["bbox"] else None
            spot_sig = (
                round(float(self._pointing_spot[0]), 3),
                round(float(self._pointing_spot[1]), 3),
            )
            full_sig = (state_sig, spot_sig, bbox_sig)

            now = time.monotonic()
            state_changed = state_sig != self._last_vision_state_sig
            motion_due = (full_sig != self._last_vision_signature) and ((now - self._last_vision_emit) >= 0.1)
            should_emit = force_emit or state_changed or motion_due
            if should_emit:
                self._last_vision_state_sig = state_sig
                self._last_vision_signature = full_sig
                self._last_vision_emit = now

        if should_emit:
            self._broadcast("vision", vision_payload)

    def _process_pipeline_frame(self, pf: CapturedFrame, concept_label: Optional[str]) -> Any:
        if self.pipeline is None:
            return None
        if self._pipeline_sig_target is not self.pipeline:
            try:
                sig = inspect.signature(self.pipeline.process)
                self._pipeline_accepts_concept_label = (
                    "concept_label" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (ValueError, TypeError):
                self._pipeline_accepts_concept_label = False
            self._pipeline_sig_target = self.pipeline

        with self._pipeline_lock:
            if self._pipeline_accepts_concept_label:
                return self.pipeline.process(pf, concept_label=concept_label)
            return self.pipeline.process(pf)

    def _perception_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._perc_event.wait(timeout=0.05):
                continue
            if self._stop_event.is_set():
                break

            with self._perc_lock:
                self._perc_event.clear()
                pf = self._latest_perc_frame
                self._latest_perc_frame = None
            if pf is None or self.pipeline is None:
                continue

            try:
                _, _, _, _, _, _, active_concept = self.live_state.snapshot()
                proc_out = self._process_pipeline_frame(pf, active_concept)
                result = proc_out[0] if isinstance(proc_out, tuple) else proc_out
                result = self._apply_anchor_override(result, active_concept=active_concept)
                with self._perc_lock:
                    self._shared_scene = result
                if result is not None:
                    with self._runtime_lock:
                        self.runtime.process_vision_update(result)
                    self._update_vision_snapshot_from_scene(result)
            except Exception as exc:
                logger.warning("Perception error: %s", exc)

    def _render_and_publish_frame(
        self,
        bgr_frame: np.ndarray,
        scene_state: Optional[SceneState],
        *,
        raw_seq: Optional[int] = None,
        capture_timestamp: Optional[float] = None,
        encode_now: bool = True,
        force_snap: bool = False,
        require_camera_enabled: bool = False,
    ) -> None:
        _, _, _, _, _, plan, active_concept = self.live_state.snapshot()
        with self._state_lock:
            override_key = self._anchor_override
            fallback_frame_id = self._last_frame_id
        effective_scene = self._apply_anchor_override(scene_state, active_concept=active_concept)

        frame = bgr_frame.copy()
        with self._render_lock:
            if require_camera_enabled and not self._camera_enabled:
                return
            if raw_seq is not None and raw_seq < self._published_raw_seq:
                return

            snap_now = force_snap or self._smoother_force_snap
            self._smoother_force_snap = False

            if effective_scene is not None:
                smoothed_opp = self._opp_smoother.smooth(
                    effective_scene.visual_opportunity,
                    capture_timestamp=capture_timestamp,
                    override_key=override_key,
                    force_snap=snap_now,
                )
                if smoothed_opp is not effective_scene.visual_opportunity:
                    effective_scene = dataclasses.replace(effective_scene, visual_opportunity=smoothed_opp)
            else:
                self._opp_smoother.smooth(
                    None,
                    capture_timestamp=capture_timestamp,
                    override_key=override_key,
                    force_snap=snap_now,
                )

            _draw_visual_opportunity._frame_id = (
                effective_scene.frame_id if effective_scene else fallback_frame_id
            )
            _draw_visual_opportunity._active_visual_id = plan.visual_id if plan else None

            try:
                _draw_visual_opportunity(
                    frame,
                    effective_scene,
                    concept_label=active_concept,
                    asset_store=self.asset_store,
                )
            except Exception as exc:
                logger.warning("Visual opportunity draw error: %s", exc)

            # NOTE: Never call _draw_integration_hud in web-streaming mode.
            if raw_seq is not None:
                self._published_raw_seq = raw_seq
            self._latest_rendered_bgr = frame
            self._latest_rendered_seq += 1
            rendered_seq = self._latest_rendered_seq

            with self._sub_lock:
                has_mjpeg_clients = self._mjpeg_clients > 0

            if encode_now or has_mjpeg_clients:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    jpg_bytes = buf.tobytes()
                    with self._frame_cond:
                        self._latest_jpeg = jpg_bytes
                        self._latest_jpeg_seq = rendered_seq
                        self._frame_seq += 1
                        self._frame_cond.notify_all()

    def _render_paused_frame(self, pause_raw_seq: Optional[int] = None) -> None:
        canvas = np.full((480, 640, 3), 22, dtype=np.uint8)
        cv2.rectangle(canvas, (20, 20), (620, 460), (90, 90, 90), 2)
        cv2.putText(
            canvas,
            "CAMERA PAUSED",
            (185, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Click Webcam Feed to resume live mirror stream",
            (120, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (175, 175, 175),
            1,
            cv2.LINE_AA,
        )
        with self._render_lock:
            if pause_raw_seq is not None and pause_raw_seq > self._published_raw_seq:
                self._published_raw_seq = pause_raw_seq
            self._latest_rendered_bgr = canvas
            self._latest_rendered_seq += 1
            rendered_seq = self._latest_rendered_seq
            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                jpg_bytes = buf.tobytes()
                with self._frame_cond:
                    self._latest_jpeg = jpg_bytes
                    self._latest_jpeg_seq = rendered_seq
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

    def _render_thread_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._render_cond:
                while self._pending_render is None and not self._stop_event.is_set():
                    self._render_cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                item = self._pending_render
                self._pending_render = None
            if item is None:
                continue
            raw_seq, raw_frame, capture_ts = item
            with self._perc_lock:
                scene = self._shared_scene
            self._render_and_publish_frame(
                raw_frame,
                scene,
                raw_seq=raw_seq,
                capture_timestamp=capture_ts,
                encode_now=False,
                require_camera_enabled=True,
            )

    def _video_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._state_lock:
                cam_enabled = self._camera_enabled
                reader = self.reader
            if not cam_enabled or reader is None:
                time.sleep(0.05)
                continue

            frame_data = reader.read_latest(timeout=0.03)
            if frame_data is None:
                continue

            img = frame_data.image
            if img is None or img.size == 0:
                continue
            cv2.flip(img, 1, dst=img)

            fid = int(frame_data.frame_id)
            ts = (
                float(frame_data.capture_timestamp)
                if frame_data.capture_timestamp is not None
                else time.monotonic()
            )

            with self._state_lock:
                if not self._camera_enabled:
                    continue
                self._raw_frame_seq += 1
                raw_seq = self._raw_frame_seq
                self._last_frame_id = fid
                self._last_raw_frame = img
                self._last_raw_timestamp = ts
                self._last_raw_seq = raw_seq

            if self.pipeline is not None:
                with self._perc_lock:
                    self._latest_perc_frame = CapturedFrame(
                        frame_id=fid,
                        capture_timestamp=ts,
                        image=img.copy(),
                    )
                    self._perc_event.set()

            with self._render_cond:
                self._pending_render = (raw_seq, img, ts)
                self._render_cond.notify()

    def push_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        frame_id: Optional[int] = None,
        capture_timestamp: Optional[float] = None,
        flip: bool = False,
    ) -> None:
        """Process/render a BGR frame and update the MJPEG stream (used by deterministic callers & tests)."""
        if bgr_frame is None or bgr_frame.size == 0:
            return
        frame = cv2.flip(bgr_frame, 1) if flip else bgr_frame.copy()
        ts = float(capture_timestamp) if capture_timestamp is not None else time.monotonic()
        with self._state_lock:
            if frame_id is None:
                self._last_frame_id += 1
                fid = self._last_frame_id
            else:
                fid = int(frame_id)
                self._last_frame_id = fid
            self._raw_frame_seq += 1
            raw_seq = self._raw_frame_seq
            self._last_raw_frame = frame
            self._last_raw_timestamp = ts
            self._last_raw_seq = raw_seq

        if self.pipeline is not None:
            with self._perc_lock:
                self._latest_perc_frame = CapturedFrame(
                    frame_id=fid,
                    capture_timestamp=ts,
                    image=frame.copy(),
                )
                last_scene = self._shared_scene
                self._perc_event.set()
        else:
            with self._perc_lock:
                last_scene = self._shared_scene

        self._render_and_publish_frame(
            frame,
            last_scene,
            raw_seq=raw_seq,
            capture_timestamp=ts,
            encode_now=True,
        )

    def ingest_scene_state(self, scene_state: SceneState) -> None:
        """Deterministic helper for injecting a SceneState (applies _anchor_override first)."""
        _, _, _, _, _, _, active_concept = self.live_state.snapshot()
        effective = self._apply_anchor_override(scene_state, active_concept=active_concept)
        with self._perc_lock:
            self._shared_scene = effective
        if effective is not None:
            with self._runtime_lock:
                self.runtime.process_vision_update(effective)
            self._update_vision_snapshot_from_scene(effective, force_emit=True)
        with self._state_lock:
            raw = self._last_raw_frame
            raw_seq = self._last_raw_seq
            raw_ts = self._last_raw_timestamp
        if raw is not None:
            self._render_and_publish_frame(
                raw,
                effective,
                raw_seq=raw_seq,
                capture_timestamp=raw_ts,
                encode_now=True,
                force_snap=True,
            )
        else:
            with self._render_lock:
                self._smoother_force_snap = True

    # ------------------------------------------------------------------
    # NLP & Fusion Callbacks
    # ------------------------------------------------------------------

    def _on_live_state_change(self, event_type: str, payload: Dict[str, Any]) -> None:
        # Hook preserved for diagnostics/extensibility; main broadcasts happen deterministically
        pass

    def _sync_fast_proc_active(self, concept: Optional[str], entity_id: Optional[str]) -> None:
        with self.fast_proc._state_lock:
            self.fast_proc.active_concept = concept
            self.fast_proc.active_entity_id = entity_id

    def _sync_deep_proc_state(self, state_dict: Optional[Dict[str, Any]]) -> None:
        dp = self.deep_proc
        if dp is None:
            return
        if state_dict is None:
            if hasattr(dp, "clear_current_state"):
                dp.clear_current_state()
            elif hasattr(dp, "current_state"):
                dp.current_state = {}
        else:
            if hasattr(dp, "set_current_state"):
                dp.set_current_state(state_dict)
            elif hasattr(dp, "current_state"):
                dp.current_state = dict(state_dict)

    def _clear_prior_active_visuals_locked(self, keep_visual_id: Optional[str] = None) -> None:
        """Must be called with self._runtime_lock held."""
        vs = self.runtime.engine.visual_state
        to_remove = [vid for vid in list(vs.active_visuals.keys()) if vid != keep_visual_id]
        with self.live_state._lock:
            live_vid = self.live_state.active_visual_id
            if live_vid and live_vid != keep_visual_id and live_vid not in to_remove:
                to_remove.append(live_vid)
            if keep_visual_id is None:
                self.live_state.active_concept = None
                self.live_state.active_visual_id = None

        for vid in to_remove:
            try:
                self.gen_engine.remove_representation(vid)
            except Exception as exc:
                logger.debug("remove_representation(%s) error: %s", vid, exc)
            vs.remove_visual(vid)

    def _on_plan_emitted(self, plan: VisualPlan) -> None:
        if plan.action == ActionType.CREATE and plan.visual_id:
            self._clear_prior_active_visuals_locked(keep_visual_id=plan.visual_id)

        self.live_state.update_plan(plan)

        with self.live_state._lock:
            active_concept = self.live_state.active_concept
            active_visual_id = self.live_state.active_visual_id

        if plan.action == ActionType.REMOVE:
            self._sync_fast_proc_active(None, None)
        elif plan.action in (ActionType.CREATE, ActionType.UPDATE, ActionType.MOVE, ActionType.ANIMATE):
            if active_concept or active_visual_id:
                self._sync_fast_proc_active(active_concept, active_visual_id)

        parser, source, utterance = self._pending_pipeline_meta or ("semantic", "whisper", "")

        # Voice/NLP override clearing: MOVE, REMOVE, or CREATE with explicit spoken anchor
        rels = list(getattr(plan.semantic_state, "relationships", []) or []) if plan.semantic_state else []
        anchored_rel = next((str(r) for r in rels if "_anchored_on_" in str(r).lower()), None)
        explicit_spoken_anchor = anchored_rel is not None
        should_clear_override = (
            source != "atlas"
            and parser != "atlas"
            and (
                plan.action in (ActionType.MOVE, ActionType.REMOVE)
                or (plan.action == ActionType.CREATE and explicit_spoken_anchor)
            )
        )
        vision_override_payload: Optional[Dict[str, Any]] = None
        if should_clear_override:
            target_anchor_mode = "auto"
            placement_mode = "FREE_SPACE"
            if anchored_rel is not None:
                anchor_target = anchored_rel.lower().rsplit("_anchored_on_", 1)[-1].strip()
                if anchor_target == "hand":
                    target_anchor_mode = "hand"
                    placement_mode = "ON_HAND"
            elif (
                plan.action == ActionType.MOVE
                and plan.spatial is not None
                and plan.spatial.anchor_type == AnchorType.HAND
            ):
                target_anchor_mode = "hand"
                placement_mode = "ON_HAND"

            if self.pipeline is not None and hasattr(self.pipeline, "opportunity_detector"):
                with self._pipeline_lock:
                    self.pipeline.opportunity_detector.set_placement_mode(placement_mode)
                    if placement_mode == "FREE_SPACE":
                        self.pipeline.opportunity_detector.reset_placement()

            with self._state_lock:
                had_override = self._anchor_override is not None
                self._anchor_override = None
                self._vision_seq += 1
                self._vision_state["seq"] = self._vision_seq
                self._vision_state["anchor_mode"] = target_anchor_mode
                self._vision_state["anchor_locked"] = False
                if had_override:
                    self._vision_state["visual_opportunity"] = {
                        "available": False,
                        "type": None,
                        "bbox": None,
                        "center": None,
                        "region_label": None,
                    }
                    self._last_vision_state_sig = None
                    self._last_vision_signature = None
                    self._last_vision_emit = 0.0
                    vision_override_payload = json.loads(json.dumps(self._vision_state))

            if had_override:
                with self._perc_lock:
                    if (
                        self._shared_scene is not None
                        and self._shared_scene.visual_opportunity is not None
                        and self._shared_scene.visual_opportunity.source in ("ui_pointing", "ui_desk")
                    ):
                        self._shared_scene = dataclasses.replace(self._shared_scene, visual_opportunity=None)
                with self._render_lock:
                    self._smoother_force_snap = True

        if plan.action == ActionType.REMOVE and source != "atlas":
            self.runtime.engine.synchronizer.nlp_buffer.clear()
            self._sync_deep_proc_state(None)

        with self._state_lock:
            nlp_snap = dict(self._nlp_state)
            nlp_snap["parser"] = parser
            self._nlp_state = nlp_snap
            timeline_entry = {
                "id": str(uuid.uuid4()),
                "timestamp": float(plan.timestamp),
                "action": plan.action.value,
                "intent": str(nlp_snap.get("intent", "—")),
                "concept": plan.concept,
                "utterance": utterance,
                "source": source,
            }
            self._timeline.append(timeline_entry)

        if vision_override_payload is not None:
            self._broadcast("vision", vision_override_payload)

        self._broadcast(
            "pipeline",
            {
                "utterance": utterance,
                "parser": parser,
                "nlp": {
                    "intent": nlp_snap["intent"],
                    "confidence": nlp_snap["confidence"],
                    "entities": nlp_snap["entities"],
                    "coreference_resolutions": nlp_snap["coreference_resolutions"],
                },
                "plan": plan.model_dump(mode="json"),
                "active_concept": active_concept,
                "active_visual_id": active_visual_id,
                "timeline_entry": timeline_entry,
            },
        )

    def _ingest_nlp_result(self, raw: Dict[str, Any], *, parser: str, source: str) -> Optional[VisualPlan]:
        utterance = str(raw.get("text_segment", "")).strip()
        acts = raw.get("speaker_activity", []) or []
        intent = str(acts[0].get("intent", "—")) if acts else "—"
        conf = float(acts[0].get("confidence", 0.0)) if acts else 0.0
        entities = list(raw.get("semantic_graph", {}).get("entities", []) or [])
        corefs = list(raw.get("coreference_resolutions", []) or [])

        self.live_state.update_nlp(raw)
        ts = float(raw.get("timestamp") or time.time())

        with self._state_lock:
            self._transcript_state = {
                "text": utterance,
                "is_partial": bool(raw.get("is_partial", False)),
                "source": source,
                "timestamp": ts,
            }
            self._nlp_state = {
                "intent": intent,
                "confidence": conf,
                "entities": entities,
                "coreference_resolutions": corefs,
                "parser": parser,
            }

        with self._runtime_lock:
            self._pending_pipeline_meta = (parser, source, utterance)
            try:
                plan = self.runtime.process_nlp_update(json.dumps(raw))
            finally:
                self._pending_pipeline_meta = None

            if plan is not None and plan.action == ActionType.REMOVE:
                self._sync_deep_proc_state(None)
            elif parser in ("atlas", "deterministic") and (plan is None or plan.action != ActionType.NONE):
                if plan is not None and plan.action == ActionType.CREATE and not self.live_state._is_valid_concept(plan.concept):
                    pass
                else:
                    self._sync_deep_proc_state(raw)

        self._refresh_rendered_frame()
        return plan

    def _refresh_rendered_frame(self, *, force_snap: bool = False) -> None:
        with self._state_lock:
            raw = self._last_raw_frame
            raw_seq = self._last_raw_seq
            raw_ts = self._last_raw_timestamp
        with self._perc_lock:
            scene = self._shared_scene
        if raw is not None:
            self._render_and_publish_frame(
                raw,
                scene,
                raw_seq=raw_seq,
                capture_timestamp=raw_ts,
                encode_now=True,
                force_snap=force_snap,
            )
        elif force_snap:
            with self._render_lock:
                self._smoother_force_snap = True

    def _ui_consumer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                msg = self.ui_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if not isinstance(msg, dict):
                continue

            msg_type = msg.get("type", "")
            if msg_type == "transcript_update":
                text = str(msg.get("text", ""))
                is_partial = bool(msg.get("is_partial", True))
                self.live_state.update_transcript(text, is_partial)
                payload = {
                    "text": text,
                    "is_partial": is_partial,
                    "source": str(msg.get("source", "whisper")),
                    "timestamp": float(msg.get("timestamp") or time.time()),
                }
                with self._state_lock:
                    self._transcript_state = payload
                self._broadcast("transcript", payload)

            elif msg_type == "nlp_update":
                raw = msg.get("state", {})
                if not raw:
                    continue
                parser_raw = str(msg.get("parser", "qwen")).lower()
                parser = "deterministic" if parser_raw == "deterministic" else "semantic"
                source = str(msg.get("source", "whisper"))
                try:
                    self._ingest_nlp_result(raw, parser=parser, source=source)
                except Exception as exc:
                    logger.warning("NLP integration error: %s", exc)

    # ------------------------------------------------------------------
    # Control Actions (REST API)
    # ------------------------------------------------------------------

    def summon_concept(self, concept: str, uid: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(concept, str) or not concept.strip():
            raise ValueError("'concept' must be a non-empty string")
        cleaned = concept.strip()
        if len(cleaned) > _MAX_CONCEPT_LEN:
            raise ValueError(f"'concept' exceeds maximum length of {_MAX_CONCEPT_LEN} characters")
        if uid is not None and not isinstance(uid, str):
            raise ValueError("'uid' must be a string")
        entity_id = _slugify_concept(cleaned)
        utterance = f"Show me {cleaned}"
        now = time.time()

        transcript_payload = {
            "text": utterance,
            "is_partial": False,
            "source": "atlas",
            "timestamp": now,
        }
        self.live_state.update_transcript(utterance, False)
        with self._state_lock:
            self._transcript_state = transcript_payload
        self._broadcast("transcript", transcript_payload)

        nlp_payload = {
            "timestamp": now,
            "is_partial": False,
            "text_segment": utterance,
            "speaker_activity": [{"intent": "demonstrating", "confidence": 1.0}],
            "semantic_graph": {
                "entities": [
                    {
                        "id": entity_id,
                        "name": cleaned,
                        "class": "object",
                        "status": "new_explicit",
                    }
                ],
                "relationships": [],
                "quantities": [],
            },
            "explicit_information": [f"summon {cleaned}"] + ([f"uid:{uid}"] if uid else []),
            "inferred_information": [],
            "coreference_resolutions": [],
            "explanation_state": {
                "current_topic": cleaned,
                "active_concept": cleaned,
                "recent_entities": [cleaned],
            },
        }

        with self._runtime_lock:
            self._clear_prior_active_visuals_locked(keep_visual_id=None)
            self._sync_fast_proc_active(cleaned, entity_id)
            self._ingest_nlp_result(nlp_payload, parser="atlas", source="atlas")

        return self.get_state_snapshot()

    def submit_command(self, command: str) -> Dict[str, Any]:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("'command' must be a non-empty string")
        cleaned = command.strip()
        if len(cleaned) > _MAX_COMMAND_LEN:
            raise ValueError(f"'command' exceeds maximum length of {_MAX_COMMAND_LEN} characters")
        now = time.time()

        transcript_payload = {
            "text": cleaned,
            "is_partial": False,
            "source": "ui",
            "timestamp": now,
        }
        self.live_state.update_transcript(cleaned, False)
        with self._state_lock:
            self._transcript_state = transcript_payload
        self._broadcast("transcript", transcript_payload)

        fast_state = self.fast_proc.parse_command(cleaned)
        if fast_state is not None:
            fast_state["timestamp"] = now
            self._ingest_nlp_result(fast_state, parser="deterministic", source="ui")
            return self.get_state_snapshot()

        with self.live_state._lock:
            active_vid = self.live_state.active_visual_id

        if active_vid is None:
            noop_plan = VisualPlan(
                event_id=str(uuid.uuid4()),
                timestamp=now,
                action=ActionType.NONE,
                visual_id=None,
                concept=None,
                reason="No active visual to animate or modify.",
            )
            with self._state_lock:
                self._nlp_state = {
                    "intent": "instructing",
                    "confidence": 1.0,
                    "entities": [],
                    "coreference_resolutions": [],
                    "parser": "none",
                }
                timeline_entry = {
                    "id": str(uuid.uuid4()),
                    "timestamp": now,
                    "action": ActionType.NONE.value,
                    "intent": "instructing",
                    "concept": None,
                    "utterance": cleaned,
                    "source": "ui",
                }
                self._timeline.append(timeline_entry)
                nlp_snap = dict(self._nlp_state)
            self.live_state.update_plan(noop_plan)
            self._broadcast(
                "pipeline",
                {
                    "utterance": cleaned,
                    "parser": "none",
                    "nlp": {
                        "intent": nlp_snap["intent"],
                        "confidence": nlp_snap["confidence"],
                        "entities": nlp_snap["entities"],
                        "coreference_resolutions": nlp_snap["coreference_resolutions"],
                    },
                    "plan": noop_plan.model_dump(mode="json"),
                    "active_concept": None,
                    "active_visual_id": None,
                    "timeline_entry": timeline_entry,
                },
            )
            return self.get_state_snapshot()

        self.nlp_queue.put({"text": cleaned, "source": "ui", "timestamp": now})
        return self.get_state_snapshot()

    def set_anchor(
        self,
        mode: str,
        nx: Optional[float] = None,
        ny: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not isinstance(mode, str):
            raise ValueError("'mode' must be a string")
        mode_norm = mode.strip().lower()
        if mode_norm not in ("auto", "hand", "pointing", "desk"):
            raise ValueError(f"Invalid anchor mode: '{mode}'")

        nx_clamped = _clamp_norm(nx) if nx is not None else None
        ny_clamped = _clamp_norm(ny) if ny is not None else None

        with self._state_lock:
            if nx_clamped is not None and ny_clamped is not None:
                self._pointing_spot = (nx_clamped, ny_clamped)
            current_spot = self._pointing_spot
            frame_id = self._last_frame_id

        _, _, _, _, _, _, active_concept = self.live_state.snapshot()
        with self.live_state._lock:
            active_vid = self.live_state.active_visual_id

        if mode_norm == "auto":
            if self.pipeline is not None and hasattr(self.pipeline, "opportunity_detector"):
                with self._pipeline_lock:
                    self.pipeline.opportunity_detector.set_placement_mode("FREE_SPACE")
                    self.pipeline.opportunity_detector.reset_placement()
            reset_spatial = SpatialInfo(
                anchored=False,
                anchor_type=AnchorType.NONE,
                anchor_id=None,
                position=[0.0, 0.0, 0.0],
                orientation=[0.0, 0.0, 0.0],
                scale=1.0,
            )
            auto_event = NormalizedVisionEvent(
                timestamp=time.time(),
                frame_id=frame_id,
                left_hand_gesture=FusionGesture.NONE,
                right_hand_gesture=FusionGesture.NONE,
                visual_anchor=AnchorInfo(
                    available=False,
                    type=None,
                    bbox=None,
                    center=None,
                ),
            )
            with self._runtime_lock:
                self.runtime.engine.process_vision_update(auto_event)
                if active_vid:
                    self.runtime.engine.visual_state.update_visual(active_vid, {"spatial": reset_spatial})
                    with self.live_state._lock:
                        if self.live_state.plan is not None:
                            self.live_state.plan = self.live_state.plan.model_copy(
                                update={"spatial": reset_spatial}
                            )
                with self._state_lock:
                    self._anchor_override = None
                    self._vision_seq += 1
                    self._vision_state["seq"] = self._vision_seq
                    self._vision_state["frame_id"] = frame_id
                    self._vision_state["anchor_mode"] = "auto"
                    self._vision_state["anchor_locked"] = False
                    self._vision_state["visual_opportunity"] = {
                        "available": False,
                        "type": None,
                        "bbox": None,
                        "center": None,
                        "region_label": None,
                    }
                    self._last_vision_state_sig = None
                    self._last_vision_signature = None
                    self._last_vision_emit = 0.0
                    vision_payload = json.loads(json.dumps(self._vision_state))
            with self._perc_lock:
                if self._shared_scene is not None:
                    self._shared_scene = dataclasses.replace(self._shared_scene, visual_opportunity=None)
            self._broadcast("vision", vision_payload)
            self._refresh_rendered_frame(force_snap=True)
            return self.get_state_snapshot()

        if mode_norm == "hand":
            with self._state_lock:
                self._anchor_override = None
                self._vision_seq += 1
                self._vision_state["seq"] = self._vision_seq
                self._vision_state["anchor_mode"] = "hand"
                self._vision_state["anchor_locked"] = False
            if self.pipeline is not None and hasattr(self.pipeline, "opportunity_detector"):
                with self._pipeline_lock:
                    self.pipeline.opportunity_detector.set_placement_mode("ON_HAND")

            hand_opp = VisualOpportunity(
                state=VisualOpportunityState.AVAILABLE,
                type=VisionVisualOpportunityType.ON_HAND,
                available=True,
                bbox=(0.44, 0.44, 0.56, 0.56),
                center=(0.5, 0.5),
                width=0.12,
                height=0.12,
                score=1.0,
                source="ui_hand",
                reason="Hand anchor selected",
                region_label="PALM_CENTER",
                detector_ms=0.0,
                anchor_locked=False,
                anchor_type=VisionVisualOpportunityType.ON_HAND,
                concept_label=active_concept,
            )
            hand_event = NormalizedVisionEvent(
                timestamp=time.time(),
                frame_id=frame_id,
                left_hand_gesture=FusionGesture.NONE,
                right_hand_gesture=FusionGesture.NONE,
                visual_anchor=AnchorInfo(
                    available=True,
                    type=FusionVisualOpportunityType.ON_HAND,
                    bbox=hand_opp.bbox,
                    center=hand_opp.center,
                ),
            )
            with self._runtime_lock:
                self.runtime.engine.process_vision_update(hand_event)
                if active_vid:
                    move_payload = self.fast_proc.parse_command("Move it on my hand")
                    if move_payload is not None:
                        move_payload["timestamp"] = time.time()
                        self._ingest_nlp_result(move_payload, parser="deterministic", source="ui")

            with self._perc_lock:
                base_scene = self._shared_scene
            if base_scene is not None:
                updated_scene = dataclasses.replace(base_scene, visual_opportunity=hand_opp)
            else:
                updated_scene = SceneState(
                    frame_id=frame_id,
                    timestamp=time.monotonic(),
                    human_perception=None,
                    activity=ActivityState(
                        left_hand_gesture=VisionGesture.NONE,
                        right_hand_gesture=VisionGesture.NONE,
                    ),
                    visual_opportunity=hand_opp,
                )
            with self._perc_lock:
                self._shared_scene = updated_scene
            self._update_vision_snapshot_from_scene(updated_scene, force_emit=True)
            self._refresh_rendered_frame(force_snap=True)
            return self.get_state_snapshot()

        if mode_norm == "pointing":
            target_spot = current_spot
            with self._state_lock:
                self._anchor_override = ("pointing", target_spot)
            pinned_opp = self._build_pinned_opportunity("pointing", target_spot, active_concept)
            vis_event = NormalizedVisionEvent(
                timestamp=time.time(),
                frame_id=frame_id,
                left_hand_gesture=FusionGesture.NONE,
                right_hand_gesture=FusionGesture.POINTING,
                visual_anchor=AnchorInfo(
                    available=True,
                    type=FusionVisualOpportunityType.POINTING_TARGET,
                    bbox=pinned_opp.bbox,
                    center=pinned_opp.center,
                ),
            )
            new_spatial = SpatialInfo(
                anchored=True,
                anchor_type=AnchorType.POINTING,
                anchor_id="pointing",
                position=[target_spot[0], target_spot[1], 0.0],
            )
        else:  # "desk"
            target_spot = (0.5, 0.72)
            with self._state_lock:
                self._anchor_override = ("desk", target_spot)
            pinned_opp = self._build_pinned_opportunity("desk", target_spot, active_concept)
            vis_event = NormalizedVisionEvent(
                timestamp=time.time(),
                frame_id=frame_id,
                left_hand_gesture=FusionGesture.NONE,
                right_hand_gesture=FusionGesture.NONE,
                visual_anchor=AnchorInfo(
                    available=True,
                    type=FusionVisualOpportunityType.BACKGROUND,
                    bbox=pinned_opp.bbox,
                    center=pinned_opp.center,
                ),
            )
            new_spatial = SpatialInfo(
                anchored=True,
                anchor_type=AnchorType.WORLD,
                anchor_id="desk",
                position=[target_spot[0], target_spot[1], 0.0],
            )

        with self._runtime_lock:
            self.runtime.engine.process_vision_update(vis_event)
            if active_vid:
                self.gen_engine.update_representation(active_vid, {"position": new_spatial.position})
                self.runtime.engine.visual_state.update_visual(active_vid, {"spatial": new_spatial})
                with self.live_state._lock:
                    if self.live_state.plan is not None:
                        self.live_state.plan = self.live_state.plan.model_copy(
                            update={"spatial": new_spatial}
                        )

        with self._perc_lock:
            base_scene = self._shared_scene
        updated_scene = self._apply_anchor_override(base_scene, active_concept=active_concept)
        with self._perc_lock:
            self._shared_scene = updated_scene
        self._update_vision_snapshot_from_scene(updated_scene, force_emit=True)
        self._refresh_rendered_frame(force_snap=True)
        return self.get_state_snapshot()

    def clear_visual(self) -> Dict[str, Any]:
        now = time.time()
        with self._runtime_lock:
            with self.live_state._lock:
                prev_vid = self.live_state.active_visual_id
                prev_concept = self.live_state.active_concept
            self._clear_prior_active_visuals_locked(keep_visual_id=None)

            ctx = self.runtime.engine.context_manager.get_context()
            ctx.active_concept = ""
            ctx.current_topic = ""
            ctx.recent_entities.clear()
            ctx.coreference_map.clear()
            self.runtime.engine.synchronizer.nlp_buffer.clear()

            self._sync_fast_proc_active(None, None)
            self._sync_deep_proc_state(None)

            clear_plan = VisualPlan(
                event_id=str(uuid.uuid4()),
                timestamp=now,
                action=ActionType.REMOVE,
                visual_id=prev_vid,
                concept=prev_concept,
                reason="Active visual cleared from UI.",
            )
            self.live_state.update_plan(clear_plan)

        with self._state_lock:
            nlp_snap = {
                "intent": "instructing",
                "confidence": 1.0,
                "entities": [],
                "coreference_resolutions": [],
                "parser": "ui",
            }
            self._nlp_state = nlp_snap
            timeline_entry = {
                "id": str(uuid.uuid4()),
                "timestamp": now,
                "action": ActionType.REMOVE.value,
                "intent": "instructing",
                "concept": prev_concept,
                "utterance": "Clear 3D",
                "source": "ui",
            }
            self._timeline.append(timeline_entry)

        self._broadcast(
            "pipeline",
            {
                "utterance": "Clear 3D",
                "parser": "ui",
                "nlp": {
                    "intent": nlp_snap["intent"],
                    "confidence": nlp_snap["confidence"],
                    "entities": nlp_snap["entities"],
                    "coreference_resolutions": nlp_snap["coreference_resolutions"],
                },
                "plan": clear_plan.model_dump(mode="json"),
                "active_concept": None,
                "active_visual_id": None,
                "timeline_entry": timeline_entry,
            },
        )
        self._refresh_rendered_frame()
        return self.get_state_snapshot()

    def reset_visual(self) -> Dict[str, Any]:
        if self.pipeline is not None and hasattr(self.pipeline, "opportunity_detector"):
            with self._pipeline_lock:
                self.pipeline.opportunity_detector.set_placement_mode("FREE_SPACE")
                self.pipeline.opportunity_detector.reset_placement()

        with self._state_lock:
            frame_id = self._last_frame_id
            self._anchor_override = None
            self._vision_seq += 1
            self._vision_state["seq"] = self._vision_seq
            self._vision_state["frame_id"] = frame_id
            self._vision_state["anchor_mode"] = "auto"
            self._vision_state["anchor_locked"] = False
            self._vision_state["visual_opportunity"] = {
                "available": False,
                "type": None,
                "bbox": None,
                "center": None,
                "region_label": None,
            }
            self._last_vision_state_sig = None
            self._last_vision_signature = None
            self._last_vision_emit = 0.0
            vision_payload = json.loads(json.dumps(self._vision_state))

        with self._perc_lock:
            if self._shared_scene is not None:
                self._shared_scene = dataclasses.replace(self._shared_scene, visual_opportunity=None)

        with self._runtime_lock:
            self.runtime.engine.process_vision_update(
                NormalizedVisionEvent(
                    timestamp=time.time(),
                    frame_id=frame_id,
                    left_hand_gesture=FusionGesture.NONE,
                    right_hand_gesture=FusionGesture.NONE,
                    visual_anchor=AnchorInfo(
                        available=False,
                        type=None,
                        bbox=None,
                        center=None,
                    ),
                )
            )
            with self.live_state._lock:
                visual_id = self.live_state.active_visual_id
            if visual_id:
                self.gen_engine.update_representation(
                    visual_id,
                    {"scale": 1.0, "position": [0.0, 0.0, 0.0]},
                )
                model = self.gen_engine.instant_engine._active_visuals.get(visual_id)
                if model is not None:
                    with model._lock:
                        model.root.rotation[:] = [0.0, 0.0, 0.0]
                self.gen_engine.instant_engine.animation_engine.rebase(visual_id)

                reset_spatial = SpatialInfo(
                    anchored=False,
                    anchor_type=AnchorType.NONE,
                    anchor_id=None,
                    position=[0.0, 0.0, 0.0],
                    orientation=[0.0, 0.0, 0.0],
                    scale=1.0,
                )
                self.runtime.engine.visual_state.update_visual(visual_id, {"spatial": reset_spatial})
                with self.live_state._lock:
                    if self.live_state.plan is not None:
                        self.live_state.plan = self.live_state.plan.model_copy(
                            update={"spatial": reset_spatial}
                        )

        self._broadcast("vision", vision_payload)
        self._refresh_rendered_frame(force_snap=True)
        return self.get_state_snapshot()

    def set_camera_enabled(self, enabled: bool) -> Dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ValueError("'enabled' must be a boolean")

        with self._camera_lifecycle_lock:
            if enabled:
                with self._state_lock:
                    needs_open = self.reader is None and (self._camera_factory is not None or self.auto_start_hardware)
                if needs_open:
                    self._open_camera_and_reader()
                    if self._render_thread is None or not self._render_thread.is_alive():
                        self._render_thread = threading.Thread(
                            target=self._render_thread_loop,
                            daemon=True,
                            name="mirror-render",
                        )
                        self._render_thread.start()
                    if self._video_thread is None or not self._video_thread.is_alive():
                        self._video_thread = threading.Thread(
                            target=self._video_loop,
                            daemon=True,
                            name="mirror-video",
                        )
                        self._video_thread.start()
                with self._state_lock:
                    self._camera_enabled = True
                    self._hardware_state["camera_active"] = True
                    self._raw_frame_seq += 1
                    if self._last_raw_frame is not None:
                        self._last_raw_seq = self._raw_frame_seq
                    hw_snap = dict(self._hardware_state)
                self._refresh_rendered_frame()
            else:
                with self._state_lock:
                    self._camera_enabled = False
                    self._hardware_state["camera_active"] = False
                    reader = self.reader
                    self.reader = None
                    self._raw_frame_seq += 1
                    pause_raw_seq = self._raw_frame_seq
                    hw_snap = dict(self._hardware_state)
                with self._render_cond:
                    self._pending_render = None
                    self._render_cond.notify_all()
                if reader is not None:
                    try:
                        reader.stop()
                    except Exception as exc:
                        logger.debug("Error pausing camera reader: %s", exc)
                self._render_paused_frame(pause_raw_seq=pause_raw_seq)

            self._broadcast("hardware", hw_snap)
            return self.get_state_snapshot()

    def _reset_asr_buffers(self) -> None:
        if self.mic is not None and hasattr(self.mic, "audio_queue"):
            q = self.mic.audio_queue
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if self.asr is not None:
            self.asr._in_speech = False
            self.asr.audio_buffer = np.array([], dtype=np.float32)
            self.asr._preroll_buffer = np.array([], dtype=np.float32)
            self.asr.silence_duration = 0.0
            self.asr._speech_duration = 0.0

    def set_mic_enabled(self, enabled: bool) -> Dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ValueError("'enabled' must be a boolean")

        if enabled:
            self._reset_asr_buffers()
            self._mic_muted.clear()
        else:
            self._mic_muted.set()
            self._reset_asr_buffers()

        with self._state_lock:
            self._mic_enabled = enabled
            self._hardware_state["mic_active"] = enabled
            hw_snap = dict(self._hardware_state)

        self._broadcast("hardware", hw_snap)
        return self.get_state_snapshot()

    # ------------------------------------------------------------------
    # Readers / Snapshots
    # ------------------------------------------------------------------

    def _ensure_latest_jpeg_locked(self) -> None:
        """Lazily encode _latest_rendered_bgr when 0 MJPEG clients skipped encoding.

        Must be called with self._render_lock held.
        """
        if self._latest_rendered_bgr is not None and self._latest_jpeg_seq != self._latest_rendered_seq:
            ok, buf = cv2.imencode(".jpg", self._latest_rendered_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                jpg_bytes = buf.tobytes()
                with self._frame_cond:
                    self._latest_jpeg = jpg_bytes
                    self._latest_jpeg_seq = self._latest_rendered_seq
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._render_lock:
            self._ensure_latest_jpeg_locked()
            with self._frame_cond:
                return self._latest_jpeg

    def get_latest_frame_with_seq(self) -> Tuple[int, Optional[bytes]]:
        with self._render_lock:
            self._ensure_latest_jpeg_locked()
            with self._frame_cond:
                return self._frame_seq, self._latest_jpeg

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        with self._frame_cond:
            if self._frame_seq == last_seq and not self.is_stopped:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def get_state_snapshot(self) -> Dict[str, Any]:
        with self.live_state._lock:
            plan = self.live_state.plan
            active_concept = self.live_state.active_concept
            active_visual_id = self.live_state.active_visual_id

        with self._state_lock:
            transcript = dict(self._transcript_state)
            nlp = dict(self._nlp_state)
            vision = json.loads(json.dumps(self._vision_state))
            hardware = dict(self._hardware_state)
            timeline = list(reversed(self._timeline))

        return {
            "transcript": transcript,
            "nlp": nlp,
            "plan": plan.model_dump(mode="json") if plan is not None else None,
            "active_concept": active_concept,
            "active_visual_id": active_visual_id,
            "vision": vision,
            "hardware": hardware,
            "timeline": timeline,
        }

    def get_health(self) -> Dict[str, Any]:
        cam_opened = bool(self.camera is not None and getattr(self.camera, "is_opened", lambda: False)())
        cam_fps = 0.0
        if self.reader is not None:
            cam_fps = float(getattr(self.reader, "capture_fps", 0.0))
        elif self.camera is not None:
            cam_fps = float(getattr(self.camera, "actual_fps", 0.0))

        mic_listening = bool(
            self._mic_enabled
            and not self._mic_muted.is_set()
            and (self.mic is None or getattr(self.mic, "is_listening", True))
        )
        whisper_ready = bool(self.asr is not None)
        perception_ready = bool(self.pipeline is not None)

        with self._sub_lock:
            sse_count = len(self._subscribers)
            mjpeg_count = self._mjpeg_clients

        if self.auto_start_hardware:
            ok = (self._startup_error is None) and (cam_opened or not self._camera_enabled)
        else:
            ok = self._startup_error is None

        payload: Dict[str, Any] = {
            "ok": ok,
            "camera": {
                "enabled": self._camera_enabled,
                "opened": cam_opened,
                "device": self.device,
                "fps": round(cam_fps, 2),
            },
            "perception": {"ready": perception_ready},
            "mic": {
                "enabled": self._mic_enabled,
                "listening": mic_listening,
                "device": self.mic_device,
            },
            "whisper": {
                "ready": whisper_ready,
                "model": DEFAULT_WHISPER_MODEL,
            },
            "ollama": {"model": self.model_name},
            "clients": {"sse": sse_count, "mjpeg": mjpeg_count},
        }
        if self._startup_error:
            payload["error"] = self._startup_error
        return payload
