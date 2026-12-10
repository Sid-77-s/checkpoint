"""
integration/tests/test_web_server.py — Deterministic integration tests for
LiveMirrorSession, MirrorHttpServer, MirrorRequestHandler, and mirror_server.py.
"""

from __future__ import annotations

import json
import queue
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT),
    str(ROOT / "MagicMirror_Visualisation"),
    str(ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"),
    str(ROOT / "magic_mirror_nlp" / "nlp"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import integration_live_demo as demo
import mirror_server
from integration.generation import GenerationEngine
from integration.multimodal_fusion.schemas import ActionType
from integration.web.server import MirrorHttpServer
from integration.web.session import LiveMirrorSession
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


class _FakeMic:
    def __init__(self) -> None:
        self.audio_queue: queue.Queue = queue.Queue()
        self.is_listening = True

    def start_listening(self) -> None:
        self.is_listening = True

    def stop_listening(self) -> None:
        self.is_listening = False


class _FakeAsr:
    def __init__(self) -> None:
        self._in_speech = True
        self.audio_buffer = np.ones(1600, dtype=np.float32)
        self._preroll_buffer = np.ones(320, dtype=np.float32)
        self.silence_duration = 0.25
        self._speech_duration = 0.8

    def stop_transcribing(self) -> None:
        pass


class _StubQwenExtractor:
    def __init__(self) -> None:
        self.is_running = False
        self._thread = None
        self.received: list[str] = []

    def start_processing(self, nlp_queue: queue.Queue, ui_queue: queue.Queue) -> None:
        self.is_running = True

        def _loop() -> None:
            while self.is_running:
                try:
                    item = nlp_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                text = item.get("text", "")
                self.received.append(text)
                ui_queue.put({
                    "type": "nlp_update",
                    "parser": "qwen",
                    "source": item.get("source", "ui"),
                    "state": {
                        "timestamp": time.time(),
                        "is_partial": False,
                        "text_segment": text,
                        "speaker_activity": [{"intent": "instructing", "confidence": 0.92}],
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


@pytest.fixture
def server_ctx(tmp_path):
    store = ConceptAssetStore(asset_dir=ROOT / "assets")
    cat_db = ROOT / "assets" / "catalogue.db"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=ROOT / "assets",
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    stub_qwen = _StubQwenExtractor()

    static_dir = tmp_path / "dist"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>Magic Mirror UI</body></html>", encoding="utf-8")
    (static_dir / "app.js").write_text("console.log('mirror');", encoding="utf-8")
    (static_dir / "theme.css").write_text("body { color: #000; }", encoding="utf-8")

    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
        qwen_extractor=stub_qwen,
    )
    session.mic = _FakeMic()
    session._wrap_audio_queue_with_mute_gate(session.mic.audio_queue)
    session.asr = _FakeAsr()
    session.start()

    srv = MirrorHttpServer(("127.0.0.1", 0), session=session, static_dir=static_dir, assets_dir=ROOT / "assets")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        yield SimpleNamespace(
            base_url=base_url,
            port=port,
            session=session,
            server=srv,
            gen=gen,
            store=store,
            qwen=stub_qwen,
            static_dir=static_dir,
        )
    finally:
        session.stop()
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_live_state_on_state_change_hook_preserves_signature():
    events = []
    ls = demo.LiveState(on_state_change=lambda kind, data: events.append((kind, data)))
    ls.update_transcript("hello", True)
    ls.update_nlp({"speaker_activity": [{"intent": "explaining", "confidence": 0.9}], "semantic_graph": {"entities": []}})
    assert [e[0] for e in events] == ["transcript", "nlp"]


def test_health_state_and_static_serving(server_ctx):
    base = server_ctx.base_url

    code, health = _http_json(f"{base}/api/health")
    assert code == 200
    assert health["ok"] is True
    assert "camera" in health and "mic" in health and "clients" in health

    code, state = _http_json(f"{base}/api/state")
    assert code == 200
    assert state["active_concept"] is None
    assert state["vision"]["anchor_mode"] == "auto"

    # Frame returns 503 before first frame
    code, _, _ = _http_bytes(f"{base}/api/video/frame.jpg")
    assert code == 503

    # Static routes, MIME types, SPA fallback, and assets fallback
    code, ctype, body = _http_bytes(f"{base}/")
    assert code == 200 and "text/html" in ctype and b"Magic Mirror UI" in body

    code, ctype, _ = _http_bytes(f"{base}/app.js")
    assert code == 200 and "javascript" in ctype

    code, ctype, _ = _http_bytes(f"{base}/theme.css")
    assert code == 200 and "text/css" in ctype

    code, ctype, manifest_bytes = _http_bytes(f"{base}/assets/manifest.json")
    assert code == 200 and "application/json" in ctype and b"models" in manifest_bytes

    # Path traversal blocked (404, not leaking outside root)
    code, _, _ = _http_bytes(f"{base}/assets/../../mirror_server.py")
    assert code == 404


def test_summon_single_active_visual_and_followup_commands(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session

    # Validation check
    code, err = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "   "})
    assert code == 400 and err["ok"] is False

    # Summon Saturn
    code, res = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Saturn", "uid": "mm_astronomy_saturn"})
    assert code == 200 and res["ok"] is True
    state = res["state"]
    assert state["active_concept"] == "Saturn"
    assert state["plan"]["action"] == "CREATE"
    assert state["active_visual_id"] == "saturn"
    assert list(session.gen_engine.instant_engine._active_visuals.keys()) == ["saturn"]
    assert session.fast_proc.active_concept == "Saturn"
    assert session.fast_proc.active_entity_id == "saturn"

    # Summon multi-word parenthetical concept: replaces Saturn cleanly
    code, res = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Water Molecule (H2O)"})
    assert code == 200 and res["ok"] is True
    state = res["state"]
    assert state["active_concept"] == "Water Molecule (H2O)"
    assert state["plan"]["action"] == "CREATE"
    assert "saturn" not in session.gen_engine.instant_engine._active_visuals
    assert list(session.gen_engine.instant_engine._active_visuals.keys()) == [state["active_visual_id"]]
    assert session.fast_proc.active_concept == "Water Molecule (H2O)"

    # Re-summoning the exact same concept still resolves to CREATE (not UPDATE)
    code, res = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Water Molecule (H2O)"})
    assert code == 200 and res["state"]["plan"]["action"] == "CREATE"

    # Follow-up deterministic command resolves "it" via synced FastProcessor
    code, res = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it spin"})
    assert code == 200
    assert res["state"]["plan"]["action"] == "ANIMATE"
    assert res["state"]["plan"]["visual_id"] == res["state"]["active_visual_id"]
    assert res["state"]["plan"]["animation"]["type"] == "spin"

    # Non-deterministic follow-up routes to QwenExtractor when visual is active
    code, _ = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it shimmer like sapphire"})
    assert code == 200
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not server_ctx.qwen.received:
        time.sleep(0.02)
    assert "Make it shimmer like sapphire" in server_ctx.qwen.received


def test_command_noop_when_no_active_visual(server_ctx):
    base = server_ctx.base_url
    code, res = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it shimmer like sapphire"})
    assert code == 200 and res["ok"] is True
    assert res["state"]["plan"]["action"] == "NONE"
    assert server_ctx.qwen.received == []

    code, err = _http_json(f"{base}/api/mirror/command", "POST", {"command": ""})
    assert code == 400 and err["ok"] is False


def test_anchors_override_frozen_scene_and_reset_clear(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session

    # Summon Saturn & push a frame
    _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Saturn"})
    session.push_frame(np.full((480, 640, 3), 100, dtype=np.uint8))

    # Pointing anchor
    code, res = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "pointing", "nx": 0.25, "ny": 0.75})
    assert code == 200
    assert res["state"]["vision"]["anchor_mode"] == "pointing"
    assert res["state"]["vision"]["anchor_locked"] is True
    assert res["state"]["vision"]["pointing_spot"] == [0.25, 0.75]
    assert res["state"]["plan"]["spatial"]["anchor_type"] == "pointing"
    assert res["state"]["plan"]["spatial"]["position"] == [0.25, 0.75, 0.0]

    # Inject a SceneState from perception claiming ON_HAND — _anchor_override MUST win!
    hand_scene = SceneState(
        frame_id=42,
        timestamp=time.monotonic(),
        human_perception=None,
        activity=ActivityState(left_hand_gesture=Gesture.NONE, right_hand_gesture=Gesture.NONE),
        visual_opportunity=VisualOpportunity(
            state=VisualOpportunityState.AVAILABLE,
            type=VisualOpportunityType.ON_HAND,
            available=True,
            bbox=(0.4, 0.4, 0.6, 0.6),
            center=(0.5, 0.5),
            width=0.2,
            height=0.2,
            score=0.9,
            source="left_hand",
            reason="palm",
            region_label="PALM_CENTER",
            detector_ms=1.0,
        ),
    )
    with patch.object(demo, "_draw_integration_hud") as hud_mock:
        session.ingest_scene_state(hand_scene)
        hud_mock.assert_not_called()

    _, state_after = _http_json(f"{base}/api/state")
    assert state_after["vision"]["anchor_mode"] == "pointing"
    assert state_after["vision"]["visual_opportunity"]["type"] == "pointing_target"

    # Desk anchor preserves anchor_mode == "desk"
    code, res = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "desk"})
    assert code == 200
    assert res["state"]["vision"]["anchor_mode"] == "desk"
    assert res["state"]["vision"]["anchor_locked"] is True

    # Hand anchor
    code, res = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "hand"})
    assert code == 200
    assert res["state"]["vision"]["anchor_mode"] == "hand"
    assert res["state"]["plan"]["spatial"]["anchor_type"] == "hand"

    # Invalid anchor mode -> 400
    code, _ = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "ceiling"})
    assert code == 400

    # Reset visual: clears override, resets scale=1.0, position=[0,0,0], rotation=[0,0,0]
    model = session.gen_engine.instant_engine._active_visuals["saturn"]
    with model._lock:
        model.root.rotation[:] = [0.5, 1.2, 0.3]
        model.root.scale[:] = [2.0, 2.0, 2.0]
    code, res = _http_json(f"{base}/api/mirror/reset", "POST", {})
    assert code == 200
    assert res["state"]["vision"]["anchor_mode"] == "auto"
    assert np.allclose(model.root.rotation, [0.0, 0.0, 0.0])
    assert np.allclose(model.root.scale, [1.0, 1.0, 1.0])
    assert np.allclose(model.root.position, [0.0, 0.0, 0.0])

    # Clear visual
    code, res = _http_json(f"{base}/api/mirror/clear", "POST", {})
    assert code == 200
    assert res["state"]["active_concept"] is None
    assert res["state"]["active_visual_id"] is None
    assert session.fast_proc.active_concept is None
    assert session.fast_proc.active_entity_id is None
    assert len(session.gen_engine.instant_engine._active_visuals) == 0


def test_camera_and_mic_toggles(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session

    # Camera off renders paused JPEG frame
    code, res = _http_json(f"{base}/api/mirror/camera", "POST", {"enabled": False})
    assert code == 200 and res["state"]["hardware"]["camera_active"] is False
    code, ctype, jpg = _http_bytes(f"{base}/api/video/frame.jpg")
    assert code == 200 and ctype == "image/jpeg" and len(jpg) > 500

    code, res = _http_json(f"{base}/api/mirror/camera", "POST", {"enabled": True})
    assert code == 200 and res["state"]["hardware"]["camera_active"] is True

    code, _ = _http_json(f"{base}/api/mirror/camera", "POST", {"enabled": "yes"})
    assert code == 400

    # Mic mute gates audio_queue and resets Whisper buffers
    session.mic.audio_queue.put((b"\x01\x00" * 100, 1.0))
    assert not session.mic.audio_queue.empty()

    code, res = _http_json(f"{base}/api/mirror/mic", "POST", {"enabled": False})
    assert code == 200 and res["state"]["hardware"]["mic_active"] is False
    assert session.mic.audio_queue.empty()
    assert session.asr._in_speech is False
    assert session.asr.audio_buffer.size == 0
    assert session.asr._preroll_buffer.size == 0
    assert session.asr.silence_duration == 0.0
    assert session.asr._speech_duration == 0.0

    # While muted, incoming audio chunks are discarded
    session.mic.audio_queue.put((b"\x02\x00" * 100, 2.0))
    assert session.mic.audio_queue.empty()

    # Unmute re-opens gate
    code, res = _http_json(f"{base}/api/mirror/mic", "POST", {"enabled": True})
    assert code == 200 and res["state"]["hardware"]["mic_active"] is True
    session.mic.audio_queue.put((b"\x03\x00" * 100, 3.0))
    assert not session.mic.audio_queue.empty()


def test_mjpeg_and_sse_streaming_and_clean_shutdown(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session

    session.push_frame(np.full((240, 320, 3), 90, dtype=np.uint8))

    # 1. Verify MJPEG stream headers and parse a complete JPEG part
    with urllib.request.urlopen(f"{base}/api/video/stream", timeout=5.0) as resp:
        assert resp.status == 200
        assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
        boundary = resp.readline()
        assert boundary.strip() == b"--frame"
        ctype_line = resp.readline()
        assert b"Content-Type: image/jpeg" in ctype_line
        clen_line = resp.readline()
        assert clen_line.lower().startswith(b"content-length:")
        clen = int(clen_line.split(b":", 1)[1].strip())
        blank = resp.readline()
        assert blank == b"\r\n"
        jpeg_payload = resp.read(clen)
        assert len(jpeg_payload) == clen
        assert jpeg_payload[:2] == b"\xff\xd8"  # JPEG SOI marker

    # 2. Verify SSE initial snapshot + live pipeline event + clean disconnect
    sse_req = urllib.request.Request(f"{base}/api/events", method="GET")
    with urllib.request.urlopen(sse_req, timeout=5.0) as sse_resp:
        assert sse_resp.status == 200
        assert "text/event-stream" in sse_resp.headers.get("Content-Type", "")

        lines: list[str] = []
        for _ in range(4):
            line = sse_resp.readline().decode("utf-8")
            lines.append(line)
            if line == "\n" or line == "":
                break
        assert any("event: snapshot" in l for l in lines)
        data_line = next(l for l in lines if l.startswith("data:"))
        snap_payload = json.loads(data_line[5:].strip())
        assert "vision" in snap_payload

        # Trigger summon and verify SSE emits transcript & pipeline events
        _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Saturn"})
        collected = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not any("event: pipeline" in x for x in collected):
            collected.append(sse_resp.readline().decode("utf-8"))
        assert any("event: pipeline" in x for x in collected)

    # Allow handler finally blocks to detect socket close & unregister
    deadline = time.monotonic() + 2.0
    health = {"clients": {"sse": -1, "mjpeg": -1}}
    while time.monotonic() < deadline:
        _, health = _http_json(f"{base}/api/health")
        if health["clients"]["sse"] == 0 and health["clients"]["mjpeg"] == 0:
            break
        time.sleep(0.05)
    assert health["clients"]["sse"] == 0
    assert health["clients"]["mjpeg"] == 0

    # 3. Verify session.stop() pushes None sentinel to SSE subscriber queues
    sub_q = session.subscribe()
    session.stop()
    assert sub_q.get(timeout=1.0) is None


def test_mirror_server_calls_session_stop_on_bind_oserror():
    # Occupy an ephemeral port so MirrorHttpServer bind raises OSError
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    occupied_port = blocker.getsockname()[1]

    fake_session = SimpleNamespace(
        started=False,
        stopped=False,
    )

    class _MockSession:
        def start(self):
            fake_session.started = True

        def stop(self):
            fake_session.stopped = True

    try:
        args = mirror_server.parse_args(["--host", "127.0.0.1", "--port", str(occupied_port), "--no-browser"])
        with patch.object(mirror_server, "LiveMirrorSession", return_value=_MockSession()):
            rc = mirror_server.run_server(args)
        assert rc == 1
        assert fake_session.started is True
        assert fake_session.stopped is True
    finally:
        blocker.close()


def _raw_http_request(host: str, port: int, req_bytes: bytes, timeout: float = 2.0) -> bytes:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(req_bytes)
        sock.settimeout(timeout)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(4096)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
            joined = b"".join(chunks)
            if b"\r\n\r\n" in joined:
                hdr, body = joined.split(b"\r\n\r\n", 1)
                for line in hdr.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        cl = int(line.split(b":", 1)[1].strip())
                        if len(body) >= cl:
                            return joined
        return b"".join(chunks)


def test_malformed_http_and_encoded_path_traversal_rejected(server_ctx):
    base = server_ctx.base_url
    port = server_ctx.port

    malformed_requests = [
        b"POST /api/mirror/summon HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nConnection: close\r\n\r\n{bad!",
        b"POST /api/mirror/summon HTTP/1.1\r\nHost: localhost\r\nContent-Length: 7\r\nConnection: close\r\n\r\n[1,2,3]",
        b"POST /api/mirror/summon HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnull",
        b"POST /api/mirror/summon HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\nConnection: close\r\n\r\n{}",
        b"POST /api/mirror/summon HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\nConnection: close\r\n\r\n{}",
        b"POST /api/mirror/summon HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9999999\r\nConnection: close\r\n\r\n{}",
    ]
    for req_bytes in malformed_requests:
        resp = _raw_http_request("127.0.0.1", port, req_bytes)
        status_line = resp.split(b"\r\n", 1)[0]
        assert b"400" in status_line, f"Expected 400 for {req_bytes!r}, got {status_line!r}"

    traversal_paths = [
        "/../mirror_server.py",
        "/%2e%2e/mirror_server.py",
        "/assets/%2e%2e/%2e%2e/mirror_server.py",
        "/assets/..%2f..%2fmirror_server.py",
        "/assets/%2e%2e%5c%2e%2e%5cmirror_server.py",
    ]
    for tp in traversal_paths:
        req = f"GET {tp} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode("ascii")
        resp = _raw_http_request("127.0.0.1", port, req)
        status_line = resp.split(b"\r\n", 1)[0]
        assert b"404" in status_line, f"Expected 404 for {tp}, got {status_line!r}"
        assert b"def main" not in resp and b"run_server" not in resp

    # Non-numeric nx/ny rejected
    code, err = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "pointing", "nx": "abc", "ny": 0.5})
    assert code == 400 and err["ok"] is False


def test_differential_coreference_and_idle_followup(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session

    # 1. Summon Saturn -> Make it spin -> Qwen color update
    code, res = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Saturn"})
    assert code == 200 and res["state"]["active_visual_id"] == "saturn"

    code, res = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it spin"})
    assert code == 200
    assert res["state"]["plan"]["action"] == "ANIMATE"
    assert res["state"]["plan"]["visual_id"] == "saturn"

    server_ctx.qwen.received.clear()
    code, _ = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it shimmer blue"})
    assert code == 200
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        _, st = _http_json(f"{base}/api/state")
        if st["nlp"]["parser"] == "semantic":
            break
        time.sleep(0.02)
    _, st = _http_json(f"{base}/api/state")
    assert st["nlp"]["parser"] == "semantic"
    assert st["plan"]["visual_id"] == "saturn"

    # 2. Summon Heart -> "Change it to red" must target Heart, not Saturn
    code, res = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Heart"})
    assert code == 200 and res["state"]["active_visual_id"] == "heart"

    code, res = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Change it to red"})
    assert code == 200
    assert res["state"]["plan"]["action"] == "UPDATE"
    assert res["state"]["plan"]["visual_id"] == "heart"
    assert res["state"]["plan"]["concept"] == "Heart"

    # 3. Reset -> Clear -> "Make it spin" when idle must be a NONE no-op
    code, res = _http_json(f"{base}/api/mirror/reset", "POST", {})
    assert code == 200 and res["state"]["vision"]["anchor_mode"] == "auto"

    code, res = _http_json(f"{base}/api/mirror/clear", "POST", {})
    assert code == 200 and res["state"]["active_visual_id"] is None
    assert session.fast_proc.active_concept is None

    code, res = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it spin"})
    assert code == 200 and res["state"]["plan"]["action"] == "NONE"


def test_overlong_summon_concept_rejected_or_bounded(server_ctx):
    """Regression: overlong summon concept must be rejected (400) or bounded so rendering never stalls."""
    base = server_ctx.base_url
    session = server_ctx.session
    session.push_frame(np.full((480, 640, 3), 100, dtype=np.uint8))

    t0 = time.perf_counter()
    code, res = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "A" * 2000})
    if code == 200:
        anchor_code, _ = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "pointing", "nx": 0.5, "ny": 0.5})
        elapsed = time.perf_counter() - t0
        assert anchor_code == 200
        assert elapsed < 0.5, f"Overlong summon concept stalled frame rendering ({elapsed:.2f}s)"
    else:
        assert code == 400 and res["ok"] is False


def test_anchor_rejects_non_finite_and_boolean_coordinates(server_ctx):
    """Regression: anchor endpoint must reject NaN, Infinity, and boolean nx/ny with 400."""
    port = server_ctx.port

    for bad_body in (
        b'{"mode":"pointing","nx":NaN,"ny":0.5}',
        b'{"mode":"pointing","nx":Infinity,"ny":0.5}',
        b'{"mode":"pointing","nx":true,"ny":0.5}',
    ):
        req = (
            f"POST /api/mirror/anchor HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(bad_body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + bad_body
        resp = _raw_http_request("127.0.0.1", port, req)
        status_line = resp.split(b"\r\n", 1)[0]
        assert b"400" in status_line, f"Expected 400 for {bad_body!r}, got {status_line!r}"


def test_concurrent_mutations_and_abrupt_stream_disconnects_teardown(server_ctx):
    base = server_ctx.base_url
    port = server_ctx.port
    session = server_ctx.session

    session.push_frame(np.full((240, 320, 3), 90, dtype=np.uint8))
    errors: list[str] = []
    stop_streams = threading.Event()

    def _stream_reader(endpoint: str) -> None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
                sock.sendall(f"GET {endpoint} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode("ascii"))
                sock.settimeout(0.2)
                total = 0
                while not stop_streams.is_set() and total < 4096:
                    try:
                        chunk = sock.recv(1024)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    total += len(chunk)
        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")

    def _mutator(idx: int) -> None:
        concepts = ["Saturn", "Heart", "Water Molecule (H2O)"]
        try:
            for step in range(6):
                op = (idx + step) % 5
                if op == 0:
                    code, _ = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": concepts[step % len(concepts)]})
                    assert code == 200
                elif op == 1:
                    code, _ = _http_json(f"{base}/api/mirror/command", "POST", {"command": "Make it spin"})
                    assert code == 200
                elif op == 2:
                    code, _ = _http_json(f"{base}/api/mirror/anchor", "POST", {"mode": "pointing", "nx": 0.4, "ny": 0.6})
                    assert code == 200
                elif op == 3:
                    code, _ = _http_json(f"{base}/api/mirror/reset", "POST", {})
                    assert code == 200
                else:
                    code, _ = _http_json(f"{base}/api/mirror/clear", "POST", {})
                    assert code == 200
                    session.push_frame(np.full((240, 320, 3), 85, dtype=np.uint8))
        except Exception as exc:
            errors.append(f"mutator[{idx}]: {exc}")

    stream_threads = [
        threading.Thread(target=_stream_reader, args=("/api/events",), daemon=True)
        for _ in range(3)
    ] + [
        threading.Thread(target=_stream_reader, args=("/api/video/stream",), daemon=True)
        for _ in range(3)
    ]
    mut_threads = [threading.Thread(target=_mutator, args=(i,), daemon=True) for i in range(4)]

    for t in stream_threads + mut_threads:
        t.start()
    for t in mut_threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    stop_streams.set()
    for t in stream_threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert errors == []

    # Open 3 SSE + 3 MJPEG clients during shutdown and assert prompt teardown
    open_socks: list[socket.socket] = []
    for ep in ("/api/events", "/api/events", "/api/events", "/api/video/stream", "/api/video/stream", "/api/video/stream"):
        sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        sock.sendall(f"GET {ep} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode("ascii"))
        sock.recv(256)
        open_socks.append(sock)

    t0 = time.monotonic()
    session.stop()
    server_ctx.server.shutdown()
    elapsed = time.monotonic() - t0
    for sock in open_socks:
        sock.close()
    assert elapsed < 2.0


def test_timeline_ordered_newest_first_after_more_than_18_entries(server_ctx):
    """Regression: GET /api/state['timeline'] must be newest-first so >18 entries preserve latest at index 0."""
    base = server_ctx.base_url

    code, _ = _http_json(f"{base}/api/mirror/summon", "POST", {"concept": "Saturn"})
    assert code == 200

    commands = [
        "Make it spin",
        "Make it bounce",
        "Make it orbit",
        "Make it pulse",
        "Make it hover",
        "Make it swing",
        "Make it shake",
        "Make it flip",
        "Make it rotate",
        "Pause the animation",
        "Resume the animation",
        "Stop the animation",
        "Change it to red",
        "Change it to blue",
        "Change it to green",
        "Change it to yellow",
        "Change it to orange",
        "Change it to purple",
        "Change it to pink",
        "Change it to white",
        "Make it spin",
    ]
    for cmd in commands:
        code, _ = _http_json(f"{base}/api/mirror/command", "POST", {"command": cmd})
        assert code == 200

    # Also verify overlong command is rejected cleanly
    code, err = _http_json(f"{base}/api/mirror/command", "POST", {"command": "x" * 501})
    assert code == 400 and err["ok"] is False

    code, state = _http_json(f"{base}/api/state")
    assert code == 200
    timeline = state["timeline"]
    assert len(timeline) == 1 + len(commands)
    assert timeline[0]["utterance"] == "Make it spin"
    assert timeline[1]["utterance"] == "Change it to white"
    assert timeline[-1]["utterance"] == "Show me Saturn"


def test_wake_word_pre_filters_before_fast_processor(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session
    session.fast_proc.start_processing(session.text_queue, session.nlp_queue, session.ui_queue)

    code, res = _http_json(f"{base}/api/mirror/mic", "POST", {"enabled": True, "mode": "wake_word"})
    assert code == 200
    assert res["state"]["hardware"]["mic_mode"] == "wake_word"

    # 1. Utterance without wake word is dropped before FastProcessor
    session.text_queue.put({"text": "Show me Saturn", "is_partial": False, "timestamp": time.time()})
    time.sleep(0.15)
    _, st = _http_json(f"{base}/api/state")
    assert st["active_concept"] is None
    assert server_ctx.qwen.received == []

    # 2. Utterance with "Hey Mirror," is stripped before FastProcessor and activates Saturn
    session.text_queue.put({"text": "Hey Mirror, show me Saturn", "is_partial": False, "timestamp": time.time()})
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        _, st = _http_json(f"{base}/api/state")
        if (st.get("active_concept") or "").lower() == "saturn":
            break
        time.sleep(0.02)
    _, st = _http_json(f"{base}/api/state")
    assert (st["active_concept"] or "").lower() == "saturn"
    assert st["active_visual_id"] == "saturn"
    assert st["plan"]["action"] == "CREATE"
    assert st["transcript"]["text"] == "show me Saturn"

    # 3. Follow-up within 12s wake window passes without repeating wake word
    session.text_queue.put({"text": "Make it spin", "is_partial": False, "timestamp": time.time()})
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        _, st = _http_json(f"{base}/api/state")
        if st.get("plan", {}).get("action") == "ANIMATE":
            break
        time.sleep(0.02)
    _, st = _http_json(f"{base}/api/state")
    assert st["plan"]["action"] == "ANIMATE"

    # 4. Expired wake window drops non-wake utterance, and bare "Magic Mirror" opens window cleanly
    with session._state_lock:
        session._wake_session_until = time.monotonic() - 1.0
    session.text_queue.put({"text": "Change it to red", "is_partial": False, "timestamp": time.time()})
    time.sleep(0.15)
    _, st = _http_json(f"{base}/api/state")
    assert st["plan"]["action"] == "ANIMATE"

    # Bare wake word opens 12s window without forwarding empty text
    session.text_queue.put({"text": "Magic Mirror", "is_partial": False, "timestamp": time.time()})
    with session._state_lock:
        assert session._wake_session_until > time.monotonic()
    session.text_queue.put({"text": "Change it to blue", "is_partial": False, "timestamp": time.time()})
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        _, st = _http_json(f"{base}/api/state")
        if st.get("plan", {}).get("action") == "UPDATE":
            break
        time.sleep(0.02)
    _, st = _http_json(f"{base}/api/state")
    assert st["plan"]["action"] == "UPDATE"


def test_push_to_talk_ptt_active_non_destructive_flush(server_ctx):
    from sandbox.asr.whisper_transcriber import WhisperTranscriber

    base = server_ctx.base_url
    session = server_ctx.session
    session.fast_proc.start_processing(session.text_queue, session.nlp_queue, session.ui_queue)

    class _FakeWhisperModel:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, audio_arr, **kwargs):
            self.calls += 1
            assert len(audio_arr) >= 3200
            return [
                SimpleNamespace(
                    text="Show me Saturn",
                    no_speech_prob=0.05,
                    avg_logprob=-0.2,
                    compression_ratio=1.1,
                )
            ], {}

    real_asr = WhisperTranscriber.__new__(WhisperTranscriber)
    real_asr.model_size = "base.en"
    real_asr.device = "cpu"
    real_asr.compute_type = "int8"
    real_asr.sample_rate = 16000
    real_asr.device_index = 1
    real_asr.initial_prompt = "Saturn"
    real_asr.model = _FakeWhisperModel()
    real_asr.is_transcribing = False
    real_asr.thread = None
    real_asr.audio_buffer = np.array([], dtype=np.float32)
    real_asr.max_window_seconds = 12.0
    real_asr.transcribe_interval = 0.5
    real_asr.last_transcribe_time = 0.0
    real_asr.silence_threshold = 0.015
    real_asr.noise_floor_rms = 0.004
    real_asr.silence_duration = 0.0
    real_asr.max_silence = 0.45
    real_asr.preroll_seconds = 0.35
    real_asr.min_window_duration = 0.5
    real_asr.min_speech_duration = 0.18
    real_asr.min_onset_frames = 3
    real_asr._onset_frames = 0
    real_asr._preroll_buffer = np.array([], dtype=np.float32)
    real_asr._in_speech = False
    real_asr._speech_duration = 0.0
    real_asr._dc_offset = 0.0
    real_asr._dc_initialized = False
    real_asr._last_rms = 0.0
    real_asr._last_queue_depth = 0
    real_asr._rejected_hallucinations = 0
    real_asr._buffer_lock = threading.Lock()
    session.asr = real_asr

    # Invalid ptt_active rejected with 400
    code, err = _http_json(
        f"{base}/api/mirror/mic",
        "POST",
        {"enabled": True, "mode": "push_to_talk", "ptt_active": "yes"},
    )
    assert code == 400 and err["ok"] is False

    # Entering push_to_talk without ptt_active=True gates mic closed
    code, res = _http_json(f"{base}/api/mirror/mic", "POST", {"enabled": True, "mode": "push_to_talk"})
    assert code == 200
    assert res["state"]["hardware"]["mic_mode"] == "push_to_talk"
    assert res["state"]["hardware"]["ptt_active"] is False
    assert session._mic_muted.is_set() is True

    # PTT press unmutes mic
    code, res = _http_json(
        f"{base}/api/mirror/mic",
        "POST",
        {"enabled": True, "mode": "push_to_talk", "ptt_active": True},
    )
    assert code == 200
    assert res["state"]["hardware"]["ptt_active"] is True
    assert session._mic_muted.is_set() is False

    # Simulate buffered PTT speech in audio_buffer + trailing frame in mic.audio_queue
    real_asr._in_speech = True
    real_asr.audio_buffer = np.ones(4000, dtype=np.float32) * 0.15
    pcm_chunk = (np.ones(800, dtype=np.int16) * 3000).tobytes()
    session.mic.audio_queue.put((pcm_chunk, time.time()))

    # PTT release flushes non-destructively BEFORE wiping buffers and gates mic closed
    code, res = _http_json(
        f"{base}/api/mirror/mic",
        "POST",
        {"enabled": True, "mode": "push_to_talk", "ptt_active": False},
    )
    assert code == 200
    assert res["state"]["hardware"]["ptt_active"] is False
    assert session._mic_muted.is_set() is True
    assert real_asr.model.calls == 1
    assert real_asr.audio_buffer.size == 0
    assert real_asr._in_speech is False
    assert session.mic.audio_queue.empty()

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        _, st = _http_json(f"{base}/api/state")
        if (st.get("active_concept") or "").lower() == "saturn":
            break
        time.sleep(0.02)
    _, st = _http_json(f"{base}/api/state")
    assert (st["active_concept"] or "").lower() == "saturn"
    assert st["active_visual_id"] == "saturn"
    assert st["plan"]["action"] == "CREATE"


def test_hardware_audio_telemetry_in_state_and_sse(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session

    session.asr = SimpleNamespace(
        _in_speech=True,
        audio_buffer=np.array([], dtype=np.float32),
        _preroll_buffer=np.array([], dtype=np.float32),
        silence_duration=0.0,
        _speech_duration=0.0,
        stop_transcribing=lambda: None,
        get_audio_diagnostics=lambda: {
            "rms": 0.0425,
            "noise_floor": 0.0051,
            "onset_threshold": 0.0153,
            "in_speech": True,
            "queue_depth": 1,
            "rejected_hallucinations": 2,
        },
    )

    code, state = _http_json(f"{base}/api/state")
    assert code == 200
    audio = state["hardware"]["audio"]
    assert audio["rms"] == pytest.approx(0.0425)
    assert audio["noise_floor"] == pytest.approx(0.0051)
    assert audio["onset_threshold"] == pytest.approx(0.0153)
    assert audio["in_speech"] is True
    assert audio["mode"] == "continuous"
    assert audio["rejected_hallucinations"] == 2

    sse_req = urllib.request.Request(f"{base}/api/events", method="GET")
    with urllib.request.urlopen(sse_req, timeout=5.0) as sse_resp:
        assert sse_resp.status == 200
        # Read initial snapshot and verify hardware.audio present
        snap_lines: list[str] = []
        for _ in range(6):
            line = sse_resp.readline().decode("utf-8")
            snap_lines.append(line)
            if line in ("\n", "\r\n", ""):
                break
        assert any("event: snapshot" in l for l in snap_lines)
        snap_data = json.loads(next(l for l in snap_lines if l.startswith("data:"))[5:].strip())
        assert snap_data["hardware"]["audio"]["rms"] == pytest.approx(0.0425)

        # Wait for periodic event: audio (~10 Hz)
        deadline = time.monotonic() + 2.0
        audio_evt = None
        curr_event = None
        while time.monotonic() < deadline:
            line = sse_resp.readline().decode("utf-8").strip()
            if line.startswith("event:"):
                curr_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and curr_event == "audio":
                audio_evt = json.loads(line.split(":", 1)[1].strip())
                break
        assert audio_evt is not None
        assert audio_evt["rms"] == pytest.approx(0.0425)
        assert audio_evt["noise_floor"] == pytest.approx(0.0051)
        assert audio_evt["onset_threshold"] == pytest.approx(0.0153)
        assert audio_evt["in_speech"] is True
        assert audio_evt["mode"] == "continuous"
        assert audio_evt["rejected_hallucinations"] == 2


def test_wake_word_strips_sentence_punctuation_before_fast_processor(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session
    session.fast_proc.start_processing(session.text_queue, session.nlp_queue, session.ui_queue)

    code, res = _http_json(f"{base}/api/mirror/mic", "POST", {"enabled": True, "mode": "wake_word"})
    assert code == 200
    assert res["state"]["hardware"]["mic_mode"] == "wake_word"

    session.text_queue.put({"text": "Mirror! Show me Saturn", "is_partial": False, "timestamp": time.time()})
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        _, st = _http_json(f"{base}/api/state")
        if (st.get("active_concept") or "").lower() == "saturn":
            break
        time.sleep(0.02)
    _, st = _http_json(f"{base}/api/state")
    assert (st["active_concept"] or "").lower() == "saturn"
    assert st["plan"]["action"] == "CREATE"
    assert st["transcript"]["text"] == "Show me Saturn"
    assert server_ctx.qwen.received == []


def test_cors_preflight_and_all_endpoint_headers(server_ctx):
    base = server_ctx.base_url
    session = server_ctx.session
    origin = "https://magic-mirror-loadingg.pages.dev"

    session.push_frame(np.full((120, 160, 3), 110, dtype=np.uint8))

    def _assert_cors(headers, expected_origin: str | None) -> None:
        assert headers.get("Access-Control-Allow-Origin") == expected_origin
        allow_methods = headers.get("Access-Control-Allow-Methods", "")
        assert "GET" in allow_methods and "POST" in allow_methods and "OPTIONS" in allow_methods
        assert headers.get("Access-Control-Allow-Private-Network") == "true"
        assert headers.get("Vary") == "Origin"

    # 1. OPTIONS preflight returns 204 with full CORS headers
    opt_req = urllib.request.Request(
        f"{base}/api/mirror/summon",
        method="OPTIONS",
        headers={"Origin": origin},
    )
    with urllib.request.urlopen(opt_req, timeout=5.0) as opt_resp:
        assert opt_resp.status == 204
        _assert_cors(opt_resp.headers, origin)

    # 2. JSON, frame JPEG, MJPEG stream, and SSE stream all emit CORS headers
    for ep in ("/api/health", "/api/state", "/api/video/frame.jpg", "/api/video/stream", "/api/events"):
        req = urllib.request.Request(f"{base}{ep}", method="GET", headers={"Origin": origin})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            _assert_cors(resp.headers, origin)

    # 3. Error responses (404 / 400) emit CORS headers too
    err_req = urllib.request.Request(f"{base}/api/does-not-exist", method="GET", headers={"Origin": origin})
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(err_req, timeout=5.0)
    assert exc_info.value.code == 404
    _assert_cors(exc_info.value.headers, origin)

    # 4. Disallowed origin omits Access-Control-Allow-Origin while keeping Vary: Origin
    bad_req = urllib.request.Request(
        f"{base}/api/health",
        method="GET",
        headers={"Origin": "https://evil.example.com"},
    )
    with urllib.request.urlopen(bad_req, timeout=5.0) as bad_resp:
        assert bad_resp.status == 200
        _assert_cors(bad_resp.headers, None)




