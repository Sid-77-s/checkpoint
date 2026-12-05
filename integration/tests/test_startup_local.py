"""Local-hardware startup and end-to-end readiness verification for mirror_server.py.

Launches the real ``mirror_server.py`` entrypoint against live local hardware
(webcam, microphone, MediaPipe, YOLOv8, faster-whisper, Ollama/Qwen, and built
``frontend/dist``), verifies all core HTTP/MJPEG/SSE/control endpoints, and
shuts down cleanly.

Run via pytest or directly:
    .venv\\Scripts\\python.exe -m pytest integration/tests/test_startup_local.py -v
    .venv\\Scripts\\python.exe integration/tests/test_startup_local.py
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR_SERVER = REPO_ROOT / "mirror_server.py"
FRONTEND_DIST_INDEX = REPO_ROOT / "frontend" / "dist" / "index.html"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(
    client: httpx.Client,
    base_url: str,
    proc: subprocess.Popen[str],
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: str = "no response yet"
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            stdout_tail = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(
                f"mirror_server.py exited prematurely with code {exit_code}.\n"
                f"Output:\n{stdout_tail[-4000:]}"
            )
        try:
            resp = client.get(f"{base_url}/api/health", timeout=3.0)
            if resp.status_code == 200:
                payload = resp.json()
                camera_ok = payload.get("camera", {}).get("opened", False)
                mic_ok = payload.get("mic", {}).get("listening", False)
                perc_ok = payload.get("perception", {}).get("ready", False)
                whisper_ok = payload.get("whisper", {}).get("ready", False)
                if payload.get("ok") and camera_ok and mic_ok and perc_ok and whisper_ok:
                    return payload
                last_err = f"health not fully ready yet: {payload}"
            else:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)

    raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for /api/health: {last_err}")


def _wait_for_jpeg_frame(
    client: httpx.Client,
    base_url: str,
    timeout_s: float = 20.0,
) -> bytes:
    deadline = time.monotonic() + timeout_s
    last_err = "no frame yet"
    while time.monotonic() < deadline:
        try:
            resp = client.get(f"{base_url}/api/video/frame.jpg", timeout=5.0)
            if resp.status_code == 200 and resp.content.startswith(b"\xff\xd8"):
                ctype = resp.headers.get("content-type", "")
                assert ctype.startswith("image/jpeg"), f"Unexpected frame Content-Type: {ctype}"
                assert len(resp.content) > 1000, f"JPEG frame suspiciously small: {len(resp.content)} bytes"
                return resp.content
            last_err = f"HTTP {resp.status_code} ({len(resp.content)} bytes)"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.3)

    raise TimeoutError(f"Timed out waiting for valid /api/video/frame.jpg: {last_err}")


def _verify_sse_snapshot(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    with httpx.Client(timeout=httpx.Timeout(timeout_s, read=timeout_s)) as sse_client:
        with sse_client.stream("GET", f"{base_url}/api/events") as resp:
            assert resp.status_code == 200, f"GET /api/events returned {resp.status_code}"
            ctype = resp.headers.get("content-type", "")
            assert "text/event-stream" in ctype, f"Unexpected SSE Content-Type: {ctype}"

            event_name: str | None = None
            data_lines: list[str] = []
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_lines.append(line.split(":", 1)[1].strip())
                elif line == "" and data_lines:
                    assert event_name == "snapshot", f"Expected initial SSE 'snapshot', got {event_name!r}"
                    return json.loads("\n".join(data_lines))

    raise AssertionError("SSE stream closed before emitting initial snapshot event")


def run_local_startup_verification(
    host: str = "127.0.0.1",
    port: int | None = None,
    device: int = 0,
    backend: str = "dshow",
    startup_timeout_s: float = 90.0,
) -> dict[str, Any]:
    assert MIRROR_SERVER.is_file(), f"Missing {MIRROR_SERVER}"
    assert FRONTEND_DIST_INDEX.is_file(), (
        f"Missing built frontend bundle {FRONTEND_DIST_INDEX}; run 'npm run build' in frontend/ first."
    )

    chosen_port = port or _find_free_port()
    base_url = f"http://{host}:{chosen_port}"

    cmd = [
        sys.executable,
        str(MIRROR_SERVER),
        "--host",
        host,
        "--port",
        str(chosen_port),
        "--device",
        str(device),
        "--backend",
        backend,
        "--no-browser",
    ]
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )

    try:
        with httpx.Client() as client:
            health = _wait_for_health(client, base_url, proc, timeout_s=startup_timeout_s)

            # 1. GET /
            root_resp = client.get(f"{base_url}/", timeout=5.0)
            assert root_resp.status_code == 200, f"GET / failed: {root_resp.status_code}"
            assert "text/html" in root_resp.headers.get("content-type", "")
            assert "Magic Mirror" in root_resp.text

            # 2. GET /api/state
            state_resp = client.get(f"{base_url}/api/state", timeout=5.0)
            assert state_resp.status_code == 200, f"GET /api/state failed: {state_resp.status_code}"
            state = state_resp.json()
            for required_key in ("transcript", "nlp", "vision", "hardware", "timeline"):
                assert required_key in state, f"Missing '{required_key}' in /api/state"

            # 3. GET /api/video/frame.jpg
            frame_bytes = _wait_for_jpeg_frame(client, base_url, timeout_s=20.0)

            # 4. GET /api/events initial SSE snapshot
            sse_snapshot = _verify_sse_snapshot(base_url, timeout_s=10.0)
            assert "vision" in sse_snapshot and "hardware" in sse_snapshot

            # 5. POST /api/mirror/summon -> Saturn -> POST /api/mirror/clear
            summon_resp = client.post(
                f"{base_url}/api/mirror/summon",
                json={"concept": "Saturn"},
                timeout=15.0,
            )
            assert summon_resp.status_code == 200, f"POST /api/mirror/summon failed: {summon_resp.text}"
            summon_data = summon_resp.json()
            assert summon_data.get("ok") is True
            summon_state = summon_data.get("state", {})
            assert (summon_state.get("active_concept") or "").lower() == "saturn"
            assert (summon_state.get("plan") or {}).get("action") == "CREATE"

            clear_resp = client.post(f"{base_url}/api/mirror/clear", json={}, timeout=10.0)
            assert clear_resp.status_code == 200, f"POST /api/mirror/clear failed: {clear_resp.text}"
            clear_data = clear_resp.json()
            assert clear_data.get("ok") is True
            assert clear_data.get("state", {}).get("active_concept") is None

            return {
                "base_url": base_url,
                "health": health,
                "jpeg_bytes": len(frame_bytes),
                "summon_concept": summon_state.get("active_concept"),
            }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if proc.stdout:
            proc.stdout.close()


def test_live_local_hardware_startup() -> None:
    """Verify mirror_server.py starts cleanly against local webcam, mic, and models."""
    summary = run_local_startup_verification()
    assert summary["health"]["ok"] is True
    assert summary["health"]["camera"]["opened"] is True
    assert summary["health"]["mic"]["listening"] is True
    assert summary["jpeg_bytes"] > 1000
    assert (summary["summon_concept"] or "").lower() == "saturn"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify mirror_server.py local hardware startup.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--backend", default="dshow")
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()

    summary = run_local_startup_verification(
        host=args.host,
        port=args.port or None,
        device=args.device,
        backend=args.backend,
        startup_timeout_s=args.timeout,
    )
    print(json.dumps({"ok": True, **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
