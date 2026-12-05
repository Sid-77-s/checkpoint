"""Deterministic Python E2E harness for Playwright against the real web server.

Launches ``integration/web/server.py`` + ``LiveMirrorSession`` with synthetic
camera frames, a deterministic fake microphone/ASR bridge, and a stub Qwen
extractor so Playwright E2E tests exercise the real Python HTTP/MJPEG/SSE
server and built ``frontend/dist`` without hardware or LLM flakiness.

Supports ``POST /api/test/whisper`` (``{"text": "..."}``) to inject synthetic
Whisper transcripts into ``session.text_queue`` -> ``FastProcessor`` ->
``MultimodalRuntime`` -> SSE ``transcript`` & ``pipeline`` events.

Usage:
    .venv\\Scripts\\python.exe integration/tests/e2e_harness.py --host 127.0.0.1 --port 4173
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "MagicMirror_Visualisation"),
    str(REPO_ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"),
    str(REPO_ROOT / "magic_mirror_nlp" / "nlp"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from integration.web.server import MirrorHttpServer, MirrorRequestHandler
from integration.web.session import LiveMirrorSession
from src.camera.capture import CapturedFrame
from src.perception.models import (
    ActivityState,
    Gesture,
    SceneState,
    VisualOpportunity,
    VisualOpportunityState,
    VisualOpportunityType,
)

logger = logging.getLogger("e2e_harness")


def _make_synthetic_bgr(frame_id: int, width: int = 640, height: int = 480) -> np.ndarray:
    img = np.full((height, width, 3), 246, dtype=np.uint8)
    # Subtle monochrome editorial grid + moving dot so frames are valid JPEGs
    for gx in range(40, width, 80):
        cv2.line(img, (gx, 0), (gx, height), (230, 230, 230), 1)
    for gy in range(40, height, 80):
        cv2.line(img, (0, gy), (width, gy), (230, 230, 230), 1)
    cv2.rectangle(img, (18, 18), (width - 18, height - 18), (40, 40, 40), 2)
    cx = int(width * (0.2 + 0.6 * ((frame_id % 60) / 60.0)))
    cv2.circle(img, (cx, 64), 10, (30, 30, 30), -1)
    cv2.putText(
        img,
        f"MAGIC MIRROR LIVE STREAM #{frame_id}",
        (36, height - 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (35, 35, 35),
        1,
        cv2.LINE_AA,
    )
    return img


class _FakeCamera:
    def __init__(self, device: int = 0, backend: int = 0) -> None:
        self.device = device
        self.backend = backend
        self.actual_fps = 15.0
        self._opened = False
        self._frame_id = 0

    def open(self) -> None:
        self._opened = True

    def is_opened(self) -> bool:
        return self._opened

    def read(self) -> Optional[CapturedFrame]:
        if not self._opened:
            return None
        self._frame_id += 1
        return CapturedFrame(
            frame_id=self._frame_id,
            capture_timestamp=time.monotonic(),
            image=_make_synthetic_bgr(self._frame_id),
        )

    def release(self) -> None:
        self._opened = False


class _FakeCameraReader:
    def __init__(self, camera: _FakeCamera) -> None:
        self._camera = camera
        self._running = False
        self.capture_fps = 15.0
        self._last_emit = 0.0

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False
        self._camera.release()

    def read_latest(self, timeout: float = 0.05) -> Optional[CapturedFrame]:
        if not self._running:
            time.sleep(min(timeout, 0.05))
            return None
        now = time.monotonic()
        wait = (1.0 / 15.0) - (now - self._last_emit)
        if wait > 0:
            time.sleep(min(wait, timeout))
        self._last_emit = time.monotonic()
        return self._camera.read()


class _FakeOpportunityDetector:
    def __init__(self) -> None:
        self.mode = "FREE_SPACE"

    def set_placement_mode(self, mode: str) -> None:
        self.mode = mode

    def reset_placement(self) -> None:
        self.mode = "FREE_SPACE"


class _FakeSceneBuilder:
    def __init__(self) -> None:
        self.opportunity_detector = _FakeOpportunityDetector()
        self._opened = False

    def open(self) -> None:
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def process(
        self, frame: CapturedFrame, concept_label: Optional[str] = None
    ) -> Tuple[SceneState, float, float, float, float]:
        if self.opportunity_detector.mode == "ON_HAND":
            vo_type = VisualOpportunityType.ON_HAND
            bbox = (0.20, 0.42, 0.46, 0.72)
            center = (0.33, 0.57)
            label = "ON_HAND"
        else:
            vo_type = VisualOpportunityType.IN_FRONT_OF_PERSON
            bbox = (0.32, 0.22, 0.68, 0.76)
            center = (0.50, 0.49)
            label = "IN_FRONT_OF_PERSON"

        opp = VisualOpportunity(
            state=VisualOpportunityState.AVAILABLE,
            type=vo_type,
            available=True,
            bbox=bbox,
            center=center,
            width=bbox[2] - bbox[0],
            height=bbox[3] - bbox[1],
            score=0.95,
            source="e2e_synthetic",
            reason="Synthetic E2E visual opportunity",
            region_label=label,
            detector_ms=0.5,
            concept_label=concept_label,
        )
        scene = SceneState(
            frame_id=frame.frame_id,
            timestamp=frame.capture_timestamp,
            human_perception=None,
            tracked_objects=(),
            relationships=(),
            recent_events=(),
            activity=ActivityState(
                left_hand_gesture=Gesture.NONE,
                right_hand_gesture=Gesture.NONE,
                motion="none",
            ),
            visual_opportunity=opp,
        )
        return scene, 0.5, 0.0, 0.2, 0.5


class _StubQwenExtractor:
    """Deterministic offline stub replacing Ollama/Qwen during E2E runs."""

    def __init__(self) -> None:
        self.is_running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start_processing(self, nlp_queue: queue.Queue, ui_queue: queue.Queue) -> None:
        if self.is_running:
            return
        self.is_running = True
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    item = nlp_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                text = item.get("text", "") if isinstance(item, dict) else str(item)
                words = [w for w in text.strip().split() if w.isalpha()]
                concept = words[-1].lower() if words else "object"
                state = {
                    "timestamp": time.time(),
                    "is_partial": False,
                    "text_segment": text,
                    "speaker_activity": [{"intent": "demonstrating", "confidence": 0.9}],
                    "semantic_graph": {
                        "entities": [
                            {
                                "id": concept,
                                "name": concept,
                                "class": "object",
                                "status": "new_explicit",
                            }
                        ],
                        "relationships": [],
                        "quantities": [],
                    },
                    "explicit_information": [],
                    "inferred_information": [],
                    "coreference_resolutions": [],
                    "explanation_state": {
                        "current_topic": concept,
                        "active_concept": concept,
                        "recent_entities": [concept],
                    },
                }
                ui_queue.put({"type": "nlp_update", "state": state, "parser": "semantic", "source": "whisper"})

        self._thread = threading.Thread(target=_loop, daemon=True, name="stub-qwen")
        self._thread.start()

    def stop_processing(self) -> None:
        self.is_running = False
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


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
    if session.deep_proc is not None:
        session.deep_proc.start_processing(session.nlp_queue, session.ui_queue)


class _HarnessRequestHandler(MirrorRequestHandler):
    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/test/whisper":
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            text = str(body.get("text", "")).strip()
            if not text:
                self._send_json(400, {"ok": False, "error": "'text' must be a non-empty string"})
                return

            session = self.server.session
            now = time.time()
            # Emit partial transcript then enqueue final transcript through FastProcessor -> Runtime -> SSE
            session.ui_queue.put(
                {
                    "type": "transcript_update",
                    "text": text,
                    "is_partial": True,
                    "source": "whisper",
                    "timestamp": now,
                }
            )
            session.ui_queue.put(
                {
                    "type": "transcript_update",
                    "text": text,
                    "is_partial": False,
                    "source": "whisper",
                    "timestamp": now,
                }
            )
            session.text_queue.put({"text": text, "is_partial": False, "timestamp": now})
            self._send_json(200, {"ok": True, "queued": text})
            return

        super().do_POST()


class _HarnessHttpServer(MirrorHttpServer):
    def __init__(
        self,
        server_address: Tuple[str, int],
        session: LiveMirrorSession,
        static_dir: Optional[Path] = None,
        assets_dir: Optional[Path] = None,
    ) -> None:
        self.session = session
        self.static_dir = Path(static_dir) if static_dir is not None else REPO_ROOT / "frontend" / "dist"
        self.assets_dir = Path(assets_dir) if assets_dir is not None else REPO_ROOT / "assets"
        super(MirrorHttpServer, self).__init__(server_address, _HarnessRequestHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic E2E HTTP/MJPEG/SSE test harness.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    session = LiveMirrorSession(
        device=0,
        mic_device=1,
        auto_start_hardware=False,
        camera_factory=lambda dev, backend: _FakeCamera(dev, backend),
        reader_factory=lambda cam: _FakeCameraReader(cam),
        scene_builder_factory=lambda: _FakeSceneBuilder(),
        nlp_starter=_deterministic_nlp_starter,
        qwen_extractor=_StubQwenExtractor(),
    )

    server: Optional[_HarnessHttpServer] = None
    try:
        session.start()
        # Publish one initial synthetic frame immediately so /api/video/frame.jpg & stream are instant
        session.push_frame(_make_synthetic_bgr(0), frame_id=0, flip=False)

        server = _HarnessHttpServer(
            (args.host, args.port),
            session=session,
            static_dir=REPO_ROOT / "frontend" / "dist",
            assets_dir=REPO_ROOT / "assets",
        )

        def _handle_sig(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, _handle_sig)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_sig)

        print(f"[E2E HARNESS] Listening on http://{args.host}:{args.port}/", flush=True)
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
