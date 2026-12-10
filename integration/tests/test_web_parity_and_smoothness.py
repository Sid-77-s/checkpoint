"""
integration/tests/test_web_parity_and_smoothness.py

Black-box acceptance & regression suite for Magic Mirror web streaming cadence,
display-rate Visual Opportunity smoothing, overlay purity, live gesture/pointing
SSE sync, Atlas/Qwen state epoch synchronization, voice anchor override clearing,
pause safety, and concurrent thread safety (SPEC.md §5.2).
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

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
from extraction.qwen_extractor import QwenExtractor
from integration.generation import GenerationEngine
from integration.web.server import MirrorHttpServer
from integration.web.session import LiveMirrorSession
from MagicMirror_Visualisation.src.camera.capture import CapturedFrame
from integration.adapters.asset_store import ConceptAssetStore
from MagicMirror_Visualisation.src.perception.models import (
    ActivityState,
    Gesture,
    SceneState,
    VisualOpportunity,
    VisualOpportunityState,
    VisualOpportunityType,
)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read()


def _read_sse_event(resp, deadline: float) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Read one SSE event (event + data) before deadline."""
    event_name: Optional[str] = None
    data_lines: List[str] = []
    while time.monotonic() < deadline:
        raw = resp.readline()
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if event_name is not None and data_lines:
                payload_str = "\n".join(data_lines)
                return event_name, json.loads(payload_str)
            event_name = None
            data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    return None


def _read_mjpeg_frame(resp) -> bytes:
    """Read one JPEG part from an open multipart/x-mixed-replace MJPEG response."""
    while True:
        line = resp.readline()
        if not line:
            raise EOFError("MJPEG stream ended unexpectedly")
        if line.strip() == b"--frame":
            break

    clen: Optional[int] = None
    while True:
        hdr = resp.readline()
        if not hdr:
            raise EOFError("MJPEG headers ended unexpectedly")
        if hdr in (b"\r\n", b"\n"):
            break
        if hdr.lower().startswith(b"content-length:"):
            clen = int(hdr.split(b":", 1)[1].strip())

    if clen is None or clen <= 0:
        raise ValueError(f"Invalid MJPEG Content-Length: {clen}")

    jpeg_bytes = resp.read(clen)
    if len(jpeg_bytes) != clen:
        raise EOFError(f"Short MJPEG frame read: {len(jpeg_bytes)} < {clen}")
    # Consume trailing CRLF between parts
    resp.readline()
    return jpeg_bytes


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
    if session.deep_proc is not None and hasattr(session.deep_proc, "start_processing"):
        session.deep_proc.start_processing(session.nlp_queue, session.ui_queue)


def _start_test_server(session: LiveMirrorSession, tmp_path: Path) -> Tuple[MirrorHttpServer, threading.Thread, str]:
    static_dir = tmp_path / "dist"
    static_dir.mkdir(exist_ok=True)
    (static_dir / "index.html").write_text("<html><body>Mirror Test</body></html>", encoding="utf-8")
    srv = MirrorHttpServer(
        ("127.0.0.1", 0),
        session=session,
        static_dir=static_dir,
        assets_dir=ROOT / "assets",
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{port}"


def _make_generation_engine() -> Tuple[ConceptAssetStore, GenerationEngine]:
    store = ConceptAssetStore(asset_dir=ROOT / "assets")
    cat_db = ROOT / "assets" / "catalogue.db"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=ROOT / "assets",
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    return store, gen


class _FakeCamera:
    def __init__(self, width: int = 640, height: int = 480, color: Tuple[int, int, int] = (120, 120, 120)) -> None:
        self.width = width
        self.height = height
        self.color = color
        self.actual_fps = 30.0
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
        img = np.full((self.height, self.width, 3), self.color, dtype=np.uint8)
        return CapturedFrame(
            frame_id=self._frame_id,
            capture_timestamp=time.monotonic(),
            image=img,
        )

    def release(self) -> None:
        self._opened = False


class _PacedCameraReader:
    def __init__(self, camera: _FakeCamera, fps: float = 30.0) -> None:
        self._camera = camera
        self._period = 1.0 / fps
        self._running = False
        self._next_ts = 0.0

    def start(self) -> None:
        self._running = True
        self._next_ts = time.monotonic()

    def stop(self) -> None:
        self._running = False
        self._camera.release()

    def read_latest(self, timeout: float = 0.03) -> Optional[CapturedFrame]:
        if not self._running:
            time.sleep(min(timeout, 0.02))
            return None
        now = time.monotonic()
        wait = self._next_ts - now
        if wait > 0:
            time.sleep(min(wait, timeout))
            if time.monotonic() < self._next_ts:
                return None
        self._next_ts = max(time.monotonic(), self._next_ts + self._period)
        return self._camera.read()


# ---------------------------------------------------------------------------
# 1. MJPEG Cadence & Display-Rate Smoothness Under 10 Hz Perception
# ---------------------------------------------------------------------------


def test_mjpeg_cadence_and_box_smoothness_under_async_perception(tmp_path):
    """
    Simulated 30 Hz camera + 10 Hz SceneBuilder moving pointing target x = 0.25 -> 0.75.
    Verifies >= 20 FPS, p95 inter-frame gap < 80 ms over real HTTP /api/video/stream,
    and smooth monotonic yellow box progression without 10 Hz freeze-teleports.
    """
    ramp_started_at: List[float] = []
    ramp_duration = 1.6

    class _Det:
        def __init__(self) -> None:
            self.mode = "FREE_SPACE"

        def set_placement_mode(self, mode: str) -> None:
            self.mode = mode

        def reset_placement(self) -> None:
            self.mode = "FREE_SPACE"

    class _Async10HzSceneBuilder:
        def __init__(self) -> None:
            self.opportunity_detector = _Det()

        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

        def process(self, frame: CapturedFrame, concept_label: Optional[str] = None):
            # Simulate ~95 ms MediaPipe+YOLO perception (~10 Hz)
            time.sleep(0.095)
            if not ramp_started_at:
                cx = 0.25
            else:
                frac = max(0.0, min(1.0, (time.monotonic() - ramp_started_at[0]) / ramp_duration))
                cx = 0.25 + 0.50 * frac
            bbox = (cx - 0.07, 0.35, cx + 0.07, 0.65)
            opp = VisualOpportunity(
                state=VisualOpportunityState.AVAILABLE,
                type=VisualOpportunityType.POINTING_TARGET,
                available=True,
                bbox=bbox,
                center=(cx, 0.50),
                width=0.14,
                height=0.30,
                score=0.95,
                source="sim_10hz",
                reason="Simulated pointing target",
                region_label="PINNED_POINTING",
                detector_ms=95.0,
                concept_label=concept_label,
            )
            scene = SceneState(
                frame_id=frame.frame_id,
                timestamp=frame.capture_timestamp,
                human_perception=None,
                activity=ActivityState(
                    left_hand_gesture=Gesture.NONE,
                    right_hand_gesture=Gesture.POINTING,
                ),
                visual_opportunity=opp,
            )
            return scene, 95.0, 0.0, 0.0, 95.0

    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        camera_factory=lambda dev, backend: _FakeCamera(640, 480, (120, 120, 120)),
        reader_factory=lambda cam: _PacedCameraReader(cam, fps=30.0),
        scene_builder_factory=lambda: _Async10HzSceneBuilder(),
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    try:
        # Use Heart (red 3D asset) so yellow dashed border (0, 220, 220) is cleanly separable
        code, res = _http_json(f"{base_url}/api/mirror/summon", "POST", {"concept": "Heart"})
        assert code == 200 and res["ok"] is True

        # Wait for initial perception scene & streamed frame readiness
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            c, _, _ = _http_bytes(f"{base_url}/api/video/frame.jpg")
            with session._perc_lock:
                has_scene = session._shared_scene is not None
            if c == 200 and has_scene:
                break
            time.sleep(0.03)

        timestamps: List[float] = []
        box_x_centers: List[float] = []

        with urllib.request.urlopen(f"{base_url}/api/video/stream", timeout=5.0) as stream:
            # Discard 2 warmup frames, then start the smooth 0.25 -> 0.75 ramp
            for _ in range(2):
                _read_mjpeg_frame(stream)
            ramp_started_at.append(time.monotonic())

            collect_until = ramp_started_at[0] + 1.55
            while time.monotonic() < collect_until:
                jpg = _read_mjpeg_frame(stream)
                t_recv = time.perf_counter()
                bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                assert bgr is not None
                # Invisible-box mode: zero dashed-box yellow (0, 220, 220) pixels
                yellow_mask = (bgr[:, :, 0] < 80) & (bgr[:, :, 1] > 175) & (bgr[:, :, 2] > 175)
                assert int(np.count_nonzero(yellow_mask)) == 0, "Unexpected yellow dashed-box pixels in invisible-box mode"
                # Track rendered 3D Heart red pixels for smooth progression
                red_mask = (bgr[:, :, 2] > 155) & (bgr[:, :, 0] < 100)
                ys, xs = np.where(red_mask)
                if xs.size >= 10:
                    timestamps.append(t_recv)
                    box_x_centers.append(float((xs.min() + xs.max()) * 0.5))

        assert len(timestamps) >= 30, f"Expected >= 30 streamed frames in 1.55s, got {len(timestamps)}"
        elapsed = timestamps[-1] - timestamps[0]
        fps = (len(timestamps) - 1) / elapsed
        gaps_ms = np.diff(timestamps) * 1000.0
        p95_gap_ms = float(np.percentile(gaps_ms, 95))

        assert fps >= 20.0, f"Stream cadence too low: {fps:.2f} FPS (p95 gap={p95_gap_ms:.1f} ms)"
        assert p95_gap_ms < 80.0, f"p95 inter-frame gap too high: {p95_gap_ms:.1f} ms"

        # Verify smooth rightward progression without 10 Hz freeze-teleport artifacts
        centers = np.array(box_x_centers, dtype=np.float64)
        total_travel = float(centers[-1] - centers[0])
        assert total_travel > 0.22 * 640, f"Box did not traverse enough distance: {total_travel:.1f} px"

        diffs = np.diff(centers)
        assert float(np.min(diffs)) > -6.0, f"Unexpected backward jump in box trajectory: {diffs.tolist()}"
        assert float(np.max(diffs)) < 0.08 * 640, f"Unbounded teleport jump: {float(np.max(diffs)):.1f} px"

        # During the active mid-ramp window, count longest run of frozen frames (< 0.75 px delta)
        mid_indices = [i for i, c in enumerate(centers[:-1]) if (0.29 * 640) < c < (0.68 * 640)]
        assert len(mid_indices) >= 10, "Too few frames captured during active ramp"
        max_freeze_run = 0
        cur_freeze = 0
        for idx in mid_indices:
            if abs(diffs[idx]) < 0.75:
                cur_freeze += 1
                max_freeze_run = max(max_freeze_run, cur_freeze)
            else:
                cur_freeze = 0
        assert max_freeze_run < 3, (
            f"Detected >= 3-frame freeze stair-stepping ({max_freeze_run} frames) in {centers.round(1).tolist()}"
        )
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. Streamed Video Overlay Purity (Zero OpenCV HUD)
# ---------------------------------------------------------------------------


def test_streamed_video_overlay_purity_no_opencv_hud(tmp_path):
    """
    Asserts _draw_integration_hud is never called on web frames, idle frames show only
    camera pixels, and active frames show only camera + yellow box/badge + 3D render.
    """
    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    bg_color = (110, 130, 150)
    raw_frame = np.full((480, 640, 3), bg_color, dtype=np.uint8)

    try:
        with patch.object(_demo, "_draw_integration_hud") as hud_mock:
            # Idle: no concept active -> clean camera feed only
            session.push_frame(raw_frame, frame_id=1)
            code, _, idle_jpg = _http_bytes(f"{base_url}/api/video/frame.jpg")
            assert code == 200
            idle_bgr = cv2.imdecode(np.frombuffer(idle_jpg, np.uint8), cv2.IMREAD_COLOR)
            assert idle_bgr is not None
            diff_idle = np.abs(idle_bgr.astype(np.int16) - np.array(bg_color, dtype=np.int16))
            assert float(diff_idle.max()) < 6.0, "Idle camera frame contained unexpected overlay pixels"

            # Active concept: Saturn inside central bbox
            code, res = _http_json(f"{base_url}/api/mirror/summon", "POST", {"concept": "Saturn"})
            assert code == 200 and res["ok"] is True

            scene = SceneState(
                frame_id=2,
                timestamp=time.monotonic(),
                human_perception=None,
                activity=ActivityState(left_hand_gesture=Gesture.NONE, right_hand_gesture=Gesture.NONE),
                visual_opportunity=VisualOpportunity(
                    state=VisualOpportunityState.AVAILABLE,
                    type=VisualOpportunityType.IN_FRONT_OF_PERSON,
                    available=True,
                    bbox=(0.30, 0.25, 0.65, 0.75),
                    center=(0.475, 0.50),
                    width=0.35,
                    height=0.50,
                    score=0.95,
                    source="test",
                    reason="test",
                    region_label="CENTER",
                    detector_ms=0.5,
                    concept_label="Saturn",
                ),
            )
            session.ingest_scene_state(scene)
            session.push_frame(raw_frame, frame_id=3)

            # Check both snapshot endpoint and live MJPEG stream
            code, _, snap_jpg = _http_bytes(f"{base_url}/api/video/frame.jpg")
            assert code == 200
            with urllib.request.urlopen(f"{base_url}/api/video/stream", timeout=5.0) as stream:
                stream_jpg = _read_mjpeg_frame(stream)

            hud_mock.assert_not_called()

        for jpg in (snap_jpg, stream_jpg):
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None

            # Top-right region where _draw_integration_hud used to render must stay clean camera background
            top_right = bgr[0:100, 460:640]
            diff_tr = np.abs(top_right.astype(np.int16) - np.array(bg_color, dtype=np.int16))
            assert float(diff_tr.max()) < 10.0, "Unexpected pixels outside bbox in top-right HUD zone"

            # Rendered 3D Saturn pixels inside bbox [192..416, 120..360] must differ from bg_color
            box_roi = bgr[120:360, 192:416]
            diff_roi = np.abs(box_roi.astype(np.int16) - np.array(bg_color, dtype=np.int16))
            assert int(np.count_nonzero(diff_roi.max(axis=2) > 25)) > 150, (
                "Expected rendered 3D Saturn pixels inside ROI"
            )

            # Assert zero (0, 220, 220) dashed-box yellow pixels along the bbox perimeter edges
            perim_strips = (
                bgr[118:123, 192:416],  # top edge
                bgr[358:363, 192:416],  # bottom edge
                bgr[120:360, 190:195],  # left edge
                bgr[120:360, 414:419],  # right edge
            )
            perim_yellow = sum(
                int(np.count_nonzero((s[:, :, 0] < 80) & (s[:, :, 1] > 175) & (s[:, :, 2] > 175)))
                for s in perim_strips
            )
            assert perim_yellow == 0, f"Unexpected yellow dashed-box perimeter pixels ({perim_yellow})"
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 3. Live Pointing & Gesture SSE Sync
# ---------------------------------------------------------------------------


def test_live_pointing_and_gesture_sse_sync(tmp_path):
    """
    Injecting POINTING + POINTING_TARGET updates SSE `vision` events with
    right_hand_gesture == 'pointing', anchor_mode == 'pointing' (even after
    set_anchor('hand')), and live pointing_spot == [cx, cy].
    """
    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    def _pointing_scene(fid: int, cx: float, cy: float) -> SceneState:
        return SceneState(
            frame_id=fid,
            timestamp=time.monotonic(),
            human_perception=None,
            activity=ActivityState(
                left_hand_gesture=Gesture.NONE,
                right_hand_gesture=Gesture.POINTING,
            ),
            visual_opportunity=VisualOpportunity(
                state=VisualOpportunityState.AVAILABLE,
                type=VisualOpportunityType.POINTING_TARGET,
                available=True,
                bbox=(cx - 0.10, cy - 0.10, cx + 0.10, cy + 0.10),
                center=(cx, cy),
                width=0.20,
                height=0.20,
                score=0.95,
                source="right_hand_pointing",
                reason="Live pointing target",
                region_label="POINTING_TARGET",
                detector_ms=1.0,
            ),
        )

    try:
        with urllib.request.urlopen(f"{base_url}/api/events", timeout=5.0) as sse:
            first = _read_sse_event(sse, time.monotonic() + 3.0)
            assert first is not None and first[0] == "snapshot"

            # Case A: auto mode + live pointing at (0.31, 0.42)
            session.ingest_scene_state(_pointing_scene(10, 0.31, 0.42))
            deadline = time.monotonic() + 3.0
            vision_evt = None
            while time.monotonic() < deadline:
                evt = _read_sse_event(sse, deadline)
                if evt and evt[0] == "vision" and evt[1].get("frame_id") == 10:
                    vision_evt = evt[1]
                    break
            assert vision_evt is not None
            assert vision_evt["right_hand_gesture"] == "pointing"
            assert vision_evt["anchor_mode"] == "pointing"
            assert vision_evt["pointing_spot"][0] == pytest.approx(0.31, abs=1e-3)
            assert vision_evt["pointing_spot"][1] == pytest.approx(0.42, abs=1e-3)

            # Case B: set_anchor('hand') must NOT keep anchor_mode stuck on 'hand' when user points
            code, _ = _http_json(f"{base_url}/api/mirror/anchor", "POST", {"mode": "hand"})
            assert code == 200

            session.ingest_scene_state(_pointing_scene(11, 0.74, 0.58))
            deadline = time.monotonic() + 3.0
            vision_evt_2 = None
            while time.monotonic() < deadline:
                evt = _read_sse_event(sse, deadline)
                if evt and evt[0] == "vision" and evt[1].get("frame_id") == 11:
                    vision_evt_2 = evt[1]
                    break
            assert vision_evt_2 is not None
            assert vision_evt_2["right_hand_gesture"] == "pointing"
            assert vision_evt_2["anchor_mode"] == "pointing"
            assert vision_evt_2["pointing_spot"][0] == pytest.approx(0.74, abs=1e-3)
            assert vision_evt_2["pointing_spot"][1] == pytest.approx(0.58, abs=1e-3)

        _, state_after = _http_json(f"{base_url}/api/state")
        assert state_after["vision"]["anchor_mode"] == "pointing"
        assert state_after["vision"]["pointing_spot"][0] == pytest.approx(0.74, abs=1e-3)
        assert state_after["vision"]["pointing_spot"][1] == pytest.approx(0.58, abs=1e-3)
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 4. Atlas Summon & Clear Synchronize Qwen Context
# ---------------------------------------------------------------------------


def test_summon_and_clear_sync_qwen_context(tmp_path):
    """
    Summoning 'Saturn' updates deep_proc.current_state so a subsequent Qwen-routed
    command receives 'Saturn' in context; clearing resets deep_proc.current_state.
    """

    class _ContextTrackingQwen:
        def __init__(self) -> None:
            self.is_running = False
            self._thread: Optional[threading.Thread] = None
            self._lock = threading.RLock()
            self.current_state: Dict[str, Any] = {}
            self.seen_contexts: List[Tuple[str, Dict[str, Any]]] = []

        def set_current_state(self, state_dict: Dict[str, Any]) -> None:
            with self._lock:
                self.current_state = json.loads(json.dumps(state_dict))

        def clear_current_state(self) -> None:
            with self._lock:
                self.current_state = {}

        def start_processing(self, nlp_queue: queue.Queue, ui_queue: queue.Queue) -> None:
            self.is_running = True

            def _loop() -> None:
                while self.is_running:
                    try:
                        item = nlp_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    text = item.get("text", "")
                    with self._lock:
                        ctx_copy = json.loads(json.dumps(self.current_state))
                    self.seen_contexts.append((text, ctx_copy))
                    ui_queue.put({
                        "type": "nlp_update",
                        "parser": "qwen",
                        "source": item.get("source", "ui"),
                        "state": {
                            "timestamp": time.time(),
                            "is_partial": False,
                            "text_segment": text,
                            "speaker_activity": [{"intent": "instructing", "confidence": 0.9}],
                            "semantic_graph": {
                                "entities": [{"id": "saturn", "name": "Saturn", "class": "object", "status": "existing_explicit"}],
                                "relationships": [{"subject": "saturn", "predicate": "color", "object": "blue", "type": "property", "confidence": 1.0}],
                                "quantities": [],
                            },
                            "explicit_information": [text],
                            "inferred_information": [],
                            "coreference_resolutions": [{"text_reference": "it", "resolved_entity": "saturn"}],
                            "explanation_state": {"current_topic": "Saturn", "active_concept": "Saturn", "recent_entities": ["Saturn"]},
                        },
                    })

            self._thread = threading.Thread(target=_loop, daemon=True)
            self._thread.start()

        def stop_processing(self) -> None:
            self.is_running = False
            if self._thread is not None:
                self._thread.join(timeout=1.0)

    store, gen = _make_generation_engine()
    stub_qwen = _ContextTrackingQwen()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        qwen_extractor=stub_qwen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    try:
        # 1. Summon Saturn -> deep_proc.current_state must reflect Saturn
        code, _ = _http_json(f"{base_url}/api/mirror/summon", "POST", {"concept": "Saturn"})
        assert code == 200
        assert stub_qwen.current_state.get("explanation_state", {}).get("active_concept") == "Saturn"

        # 2. Non-deterministic command routes to Qwen and receives Saturn context
        code, _ = _http_json(f"{base_url}/api/mirror/command", "POST", {"command": "Make it shimmer blue"})
        assert code == 200
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not stub_qwen.seen_contexts:
            time.sleep(0.02)
        assert len(stub_qwen.seen_contexts) == 1
        cmd_text, ctx = stub_qwen.seen_contexts[0]
        assert cmd_text == "Make it shimmer blue"
        assert ctx.get("explanation_state", {}).get("active_concept") == "Saturn"
        assert any(e.get("name") == "Saturn" for e in ctx.get("semantic_graph", {}).get("entities", []))

        # 3. Clear -> deep_proc.current_state must be cleared
        code, _ = _http_json(f"{base_url}/api/mirror/clear", "POST", {})
        assert code == 200
        assert stub_qwen.current_state == {} or not stub_qwen.current_state.get("explanation_state", {}).get("active_concept")
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 5. Out-of-Order Frame Guard (_refresh_rendered_frame vs Newer Camera Frame)
# ---------------------------------------------------------------------------


def test_refresh_rendered_frame_never_overwrites_newer_camera_frame(tmp_path):
    """
    If a newer camera frame (green) publishes while _refresh_rendered_frame is holding
    an older raw frame (blue), _published_raw_seq stays monotonic and green is kept.
    """
    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    blue_frame = np.full((240, 320, 3), (235, 25, 25), dtype=np.uint8)
    green_frame = np.full((240, 320, 3), (25, 235, 25), dtype=np.uint8)

    try:
        # Publish older blue frame
        session.push_frame(blue_frame, frame_id=1)

        orig_render = session._render_and_publish_frame
        refresh_entered = threading.Event()
        allow_refresh_finish = threading.Event()
        refresh_tid: List[int] = []

        def _intercept_render(*args, **kwargs):
            if refresh_tid and threading.get_ident() == refresh_tid[0]:
                refresh_entered.set()
                allow_refresh_finish.wait(timeout=3.0)
            return orig_render(*args, **kwargs)

        with patch.object(session, "_render_and_publish_frame", side_effect=_intercept_render):
            def _run_refresh() -> None:
                refresh_tid.append(threading.get_ident())
                session._refresh_rendered_frame()

            t_refresh = threading.Thread(target=_run_refresh, daemon=True)
            t_refresh.start()
            assert refresh_entered.wait(timeout=2.0), "_refresh_rendered_frame did not enter render"

            # Publish newer green camera frame while stale refresh is paused
            session.push_frame(green_frame, frame_id=2)
            seq_after_green = getattr(session, "_published_raw_seq", -1)
            assert seq_after_green >= 2

            # Release stale blue refresh
            allow_refresh_finish.set()
            t_refresh.join(timeout=2.0)

        seq_final = getattr(session, "_published_raw_seq", -1)
        assert seq_final >= seq_after_green, "_published_raw_seq regressed after stale refresh"

        code, _, jpg = _http_bytes(f"{base_url}/api/video/frame.jpg")
        assert code == 200
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None
        mean_bgr = bgr.mean(axis=(0, 1))
        assert mean_bgr[1] > 180 and mean_bgr[0] < 60, (
            f"Newer green frame was overwritten by older blue frame (mean BGR={mean_bgr.tolist()})"
        )
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. Concurrent Anchor Mutations & Perception Loop Thread Safety
# ---------------------------------------------------------------------------


def test_concurrent_anchor_mutations_and_perception_loop_safe(tmp_path):
    """
    Runs _perception_loop continuously while concurrently mutating anchors and resetting
    visuals across multiple threads; asserts zero exceptions and consistent final state.
    """

    class _ThreadSensitiveDetector:
        def __init__(self) -> None:
            self.mode = "FREE_SPACE"
            self._items = [1, 2, 3, 4]
            self._active_lock = threading.Lock()
            self.overlap_errors: List[str] = []

        def _enter(self, name: str) -> None:
            if not self._active_lock.acquire(blocking=False):
                self.overlap_errors.append(f"Concurrent re-entry in {name}")
                self._active_lock.acquire()

        def set_placement_mode(self, mode: str) -> None:
            self._enter("set_placement_mode")
            try:
                self.mode = mode
                self._items.clear()
                time.sleep(0.002)
                self._items.extend([1, 2, 3, 4])
            finally:
                self._active_lock.release()

        def reset_placement(self) -> None:
            self._enter("reset_placement")
            try:
                self.mode = "FREE_SPACE"
                self._items.clear()
                time.sleep(0.002)
                self._items.extend([1, 2, 3, 4])
            finally:
                self._active_lock.release()

        def step(self) -> int:
            self._enter("process")
            try:
                total = sum(self._items)
                time.sleep(0.004)
                return total
            finally:
                self._active_lock.release()

    detector = _ThreadSensitiveDetector()

    class _ConcurrentSceneBuilder:
        def __init__(self) -> None:
            self.opportunity_detector = detector

        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

        def process(self, frame: CapturedFrame, concept_label: Optional[str] = None):
            detector.step()
            vo_type = (
                VisualOpportunityType.ON_HAND
                if detector.mode == "ON_HAND"
                else VisualOpportunityType.IN_FRONT_OF_PERSON
            )
            opp = VisualOpportunity(
                state=VisualOpportunityState.AVAILABLE,
                type=vo_type,
                available=True,
                bbox=(0.35, 0.30, 0.65, 0.70),
                center=(0.50, 0.50),
                width=0.30,
                height=0.40,
                score=0.9,
                source="concurrent_test",
                reason="ok",
                region_label=detector.mode,
                detector_ms=4.0,
            )
            scene = SceneState(
                frame_id=frame.frame_id,
                timestamp=frame.capture_timestamp,
                human_perception=None,
                activity=ActivityState(left_hand_gesture=Gesture.NONE, right_hand_gesture=Gesture.NONE),
                visual_opportunity=opp,
            )
            return scene, 4.0, 0.0, 0.0, 4.0

    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        camera_factory=lambda dev, backend: _FakeCamera(320, 240, (90, 90, 90)),
        reader_factory=lambda cam: _PacedCameraReader(cam, fps=30.0),
        scene_builder_factory=lambda: _ConcurrentSceneBuilder(),
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    errors: List[str] = []
    try:
        _http_json(f"{base_url}/api/mirror/summon", "POST", {"concept": "Saturn"})

        def _mutator(tid: int) -> None:
            modes = ["auto", "hand", "pointing", "desk"]
            try:
                for i in range(15):
                    m = modes[(tid + i) % len(modes)]
                    if i % 5 == 4:
                        code, _ = _http_json(f"{base_url}/api/mirror/reset", "POST", {})
                    elif m == "pointing":
                        code, _ = _http_json(
                            f"{base_url}/api/mirror/anchor",
                            "POST",
                            {"mode": "pointing", "nx": 0.3 + 0.02 * (i % 10), "ny": 0.5},
                        )
                    else:
                        code, _ = _http_json(f"{base_url}/api/mirror/anchor", "POST", {"mode": m})
                    if code != 200:
                        errors.append(f"HTTP {code} on worker {tid} step {i}")
            except Exception as exc:
                errors.append(f"worker {tid}: {exc!r}")

        threads = [threading.Thread(target=_mutator, args=(k,), daemon=True) for k in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        assert errors == []
        assert detector.overlap_errors == [], f"Unsynchronized pipeline access: {detector.overlap_errors}"

        code, state = _http_json(f"{base_url}/api/state")
        assert code == 200
        assert state["vision"]["anchor_mode"] in {"auto", "hand", "pointing", "desk"}
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 7. Camera Pause Never Overwritten by Queued Live Frame
# ---------------------------------------------------------------------------


def test_camera_pause_never_overwritten_by_queued_live_frame(tmp_path):
    """
    Queues live frames to _render_thread and immediately disables camera;
    /api/video/frame.jpg must remain on the dark 'CAMERA PAUSED' frame.
    """
    bright_live_color = (235, 190, 40)
    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        camera_factory=lambda dev, backend: _FakeCamera(640, 480, bright_live_color),
        reader_factory=lambda cam: _PacedCameraReader(cam, fps=30.0),
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    try:
        # Wait until live bright frame is streaming
        deadline = time.monotonic() + 3.0
        live_ready = False
        while time.monotonic() < deadline:
            code, _, jpg = _http_bytes(f"{base_url}/api/video/frame.jpg")
            if code == 200:
                bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None and bgr.mean() > 110.0:
                    live_ready = True
                    break
            time.sleep(0.02)
        assert live_ready, "Timed out waiting for live camera frame"

        # Slow down _draw_visual_opportunity briefly so a live frame is actively queued/in-flight
        orig_draw = _demo._draw_visual_opportunity

        def _slow_draw(*args, **kwargs):
            time.sleep(0.03)
            return orig_draw(*args, **kwargs)

        with patch("integration.web.session._draw_visual_opportunity", side_effect=_slow_draw):
            time.sleep(0.04)
            code, res = _http_json(f"{base_url}/api/mirror/camera", "POST", {"enabled": False})
            assert code == 200 and res["state"]["hardware"]["camera_active"] is False

        # Poll frame multiple times after pause; must remain dark 'CAMERA PAUSED' canvas (~22 brightness)
        time.sleep(0.15)
        for _ in range(4):
            code, ctype, jpg = _http_bytes(f"{base_url}/api/video/frame.jpg")
            assert code == 200 and ctype == "image/jpeg"
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None
            mean_brightness = float(bgr.mean())
            assert mean_brightness < 50.0, (
                f"CAMERA PAUSED frame was overwritten by live frame (mean brightness={mean_brightness:.1f})"
            )
            time.sleep(0.04)
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 8. Voice MOVE & REMOVE Override Sticky UI Anchor
# ---------------------------------------------------------------------------


def test_voice_move_and_remove_override_ui_anchor(tmp_path):
    """
    Setting a UI pointing anchor override followed by voice 'Move it on my hand' or
    'Remove it' via text_queue -> _ui_consumer_loop clears _anchor_override and resumes
    live vision/hand anchoring.
    """
    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    try:
        code, _ = _http_json(f"{base_url}/api/mirror/summon", "POST", {"concept": "Saturn"})
        assert code == 200
        session.push_frame(np.full((240, 320, 3), 100, dtype=np.uint8), frame_id=1)

        # Pin UI pointing anchor override
        code, res = _http_json(f"{base_url}/api/mirror/anchor", "POST", {"mode": "pointing", "nx": 0.25, "ny": 0.75})
        assert code == 200
        assert res["state"]["vision"]["anchor_locked"] is True
        assert session._anchor_override is not None

        # Voice MOVE via Whisper -> FastProcessor -> ui_queue -> _ui_consumer_loop -> _on_plan_emitted
        session.text_queue.put({"text": "Move it on my hand", "is_partial": False, "timestamp": time.time()})

        deadline = time.monotonic() + 3.0
        moved_state = None
        while time.monotonic() < deadline:
            _, st = _http_json(f"{base_url}/api/state")
            if st.get("plan", {}).get("action") == "MOVE":
                moved_state = st
                break
            time.sleep(0.02)

        assert moved_state is not None, "Voice MOVE plan did not land"
        assert session._anchor_override is None
        assert moved_state["vision"]["anchor_locked"] is False

        # Live vision ON_HAND update now takes effect instead of staying pinned at (0.25, 0.75)
        hand_scene = SceneState(
            frame_id=20,
            timestamp=time.monotonic(),
            human_perception=None,
            activity=ActivityState(left_hand_gesture=Gesture.NONE, right_hand_gesture=Gesture.NONE),
            visual_opportunity=VisualOpportunity(
                state=VisualOpportunityState.AVAILABLE,
                type=VisualOpportunityType.ON_HAND,
                available=True,
                bbox=(0.45, 0.45, 0.65, 0.65),
                center=(0.55, 0.55),
                width=0.20,
                height=0.20,
                score=0.95,
                source="left_hand",
                reason="palm",
                region_label="PALM_CENTER",
                detector_ms=1.0,
            ),
        )
        session.ingest_scene_state(hand_scene)
        _, after_vision = _http_json(f"{base_url}/api/state")
        assert after_vision["vision"]["anchor_mode"] == "hand"
        assert after_vision["vision"]["visual_opportunity"]["center"][0] == pytest.approx(0.55, abs=1e-3)

        # Pin UI pointing anchor again, then speak "Remove it"
        code, res = _http_json(f"{base_url}/api/mirror/anchor", "POST", {"mode": "pointing", "nx": 0.80, "ny": 0.22})
        assert code == 200 and session._anchor_override is not None

        session.text_queue.put({"text": "Remove it", "is_partial": False, "timestamp": time.time()})
        deadline = time.monotonic() + 3.0
        removed_state = None
        while time.monotonic() < deadline:
            _, st = _http_json(f"{base_url}/api/state")
            if st.get("plan", {}).get("action") == "REMOVE":
                removed_state = st
                break
            time.sleep(0.02)

        assert removed_state is not None, "Voice REMOVE plan did not land"
        assert removed_state["active_concept"] is None
        assert removed_state["active_visual_id"] is None
        assert session._anchor_override is None
        assert removed_state["vision"]["anchor_locked"] is False
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 9. QwenExtractor Epoch Guard Discards Stale Extraction
# ---------------------------------------------------------------------------


def test_qwen_epoch_guard_discards_stale_extraction():
    """
    When _state_epoch advances (via clear_current_state / set_current_state) while
    QwenExtractor.extract() is in flight, the stale extraction is discarded and never
    updates current_state or emits to ui_queue.
    """
    extractor = QwenExtractor()
    extractor.set_current_state({
        "explanation_state": {"current_topic": "Saturn", "active_concept": "Saturn", "recent_entities": ["Saturn"]}
    })

    entered = threading.Event()
    release = threading.Event()

    stale_result = {
        "timestamp": int(time.time()),
        "is_partial": False,
        "text_segment": "Show me stale planet",
        "speaker_activity": [{"intent": "demonstrating", "confidence": 0.9}],
        "semantic_graph": {
            "entities": [{"id": "stale_planet", "name": "stale_planet", "class": "object", "status": "new_explicit"}],
            "relationships": [],
            "quantities": [],
        },
        "explicit_information": [],
        "inferred_information": [],
        "coreference_resolutions": [],
        "explanation_state": {
            "current_topic": "stale_planet",
            "active_concept": "stale_planet",
            "recent_entities": ["stale_planet"],
        },
    }

    def _slow_extract(current_text: str, context_text: str, is_partial: bool, num_predict=None):
        entered.set()
        release.wait(timeout=3.0)
        return stale_result, 0.25

    nlp_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()

    with patch.object(extractor, "warmup", return_value=True), \
         patch.object(extractor, "extract", side_effect=_slow_extract), \
         patch.object(extractor, "save_state"):
        extractor.start_processing(nlp_q, ui_q)
        try:
            nlp_q.put({"text": "Show me stale planet", "enqueued_ns": time.perf_counter_ns()})
            assert entered.wait(timeout=2.0), "QwenExtractor did not invoke extract()"

            # Advance _state_epoch while extract() is in flight
            extractor.clear_current_state()
            release.set()
            time.sleep(0.25)
        finally:
            extractor.stop_processing()

    assert ui_q.empty(), "Stale Qwen extraction should have been discarded instead of emitted to ui_queue"
    assert extractor.current_state == {}, f"current_state was polluted by stale extraction: {extractor.current_state}"


# ---------------------------------------------------------------------------
# 10. Pointing -> Auto & Reset Clear Stale Visual Opportunity and Spatial
# ---------------------------------------------------------------------------


def test_pointing_to_auto_and_reset_clear_stale_visual_opportunity_and_spatial(tmp_path):
    """
    Verifies set_anchor('pointing') -> set_anchor('auto') and reset_visual()
    clear stale visual_opportunity and plan.spatial in both HTTP state and
    broadcasted SSE 'vision' events.
    """
    store, gen = _make_generation_engine()
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        nlp_starter=_deterministic_nlp_starter,
    )
    session.start()
    srv, srv_thread, base_url = _start_test_server(session, tmp_path)

    try:
        code, res = _http_json(f"{base_url}/api/mirror/summon", "POST", {"concept": "Saturn"})
        assert code == 200 and res["ok"] is True
        session.push_frame(np.full((240, 320, 3), 100, dtype=np.uint8), frame_id=1)

        with urllib.request.urlopen(f"{base_url}/api/events", timeout=5.0) as sse:
            first = _read_sse_event(sse, time.monotonic() + 3.0)
            assert first is not None and first[0] == "snapshot"

            # 1. Pin pointing anchor at (0.25, 0.75)
            code, p_res = _http_json(
                f"{base_url}/api/mirror/anchor",
                "POST",
                {"mode": "pointing", "nx": 0.25, "ny": 0.75},
            )
            assert code == 200 and p_res["ok"] is True
            p_state = p_res["state"]
            assert p_state["vision"]["anchor_mode"] == "pointing"
            assert p_state["vision"]["visual_opportunity"]["type"] == "pointing_target"
            assert p_state["plan"]["spatial"]["anchor_type"] == "pointing"

            # Drain the pointing 'vision' SSE event
            deadline = time.monotonic() + 3.0
            pointing_evt = None
            while time.monotonic() < deadline:
                evt = _read_sse_event(sse, deadline)
                if evt and evt[0] == "vision" and evt[1].get("anchor_mode") == "pointing":
                    pointing_evt = evt[1]
                    break
            assert pointing_evt is not None

            # 2. Immediately switch back to 'auto' -> must clear stale opp & spatial
            code, a_res = _http_json(f"{base_url}/api/mirror/anchor", "POST", {"mode": "auto"})
            assert code == 200 and a_res["ok"] is True
            a_state = a_res["state"]
            assert a_state["vision"]["anchor_mode"] == "auto"
            assert a_state["vision"]["anchor_locked"] is False
            assert a_state["vision"]["visual_opportunity"]["available"] is False
            assert a_state["vision"]["visual_opportunity"]["type"] is None
            assert a_state["plan"]["spatial"]["anchor_type"] == "none"

            deadline = time.monotonic() + 3.0
            auto_evt = None
            while time.monotonic() < deadline:
                evt = _read_sse_event(sse, deadline)
                if evt and evt[0] == "vision" and evt[1].get("anchor_mode") == "auto":
                    auto_evt = evt[1]
                    break
            assert auto_evt is not None, "Did not receive SSE 'vision' event with anchor_mode == 'auto'"
            assert auto_evt["anchor_mode"] == "auto"
            assert auto_evt["visual_opportunity"]["available"] is False

            # 3. Repeat pointing -> reset_visual() -> must also clear stale opp & spatial
            code, p2_res = _http_json(
                f"{base_url}/api/mirror/anchor",
                "POST",
                {"mode": "pointing", "nx": 0.25, "ny": 0.75},
            )
            assert code == 200 and p2_res["ok"] is True
            assert p2_res["state"]["vision"]["anchor_mode"] == "pointing"
            assert p2_res["state"]["vision"]["visual_opportunity"]["type"] == "pointing_target"
            assert p2_res["state"]["plan"]["spatial"]["anchor_type"] == "pointing"

            code, r_res = _http_json(f"{base_url}/api/mirror/reset", "POST", {})
            assert code == 200 and r_res["ok"] is True
            r_state = r_res["state"]
            assert r_state["vision"]["anchor_mode"] == "auto"
            assert r_state["vision"]["anchor_locked"] is False
            assert r_state["vision"]["visual_opportunity"]["available"] is False
            assert r_state["vision"]["visual_opportunity"]["type"] is None
            assert r_state["plan"]["spatial"]["anchor_type"] == "none"
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)

