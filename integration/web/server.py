"""
integration/web/server.py — Zero-dependency stdlib ThreadingHTTPServer for
the Magic Mirror backend (REST + MJPEG + SSE + static frontend assets).
"""

from __future__ import annotations

import json
import logging
import math
import mimetypes
import queue
import select
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple
from urllib.parse import unquote, urlsplit

from integration.web.session import LiveMirrorSession

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_STATIC_DIR = _ROOT / "frontend" / "dist"
_DEFAULT_ASSETS_DIR = _ROOT / "assets"

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".task": "application/octet-stream",
    ".glb": "model/gltf-binary",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
}

_STREAM_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    OSError,
)

DEFAULT_CORS_ORIGINS: Tuple[str, ...] = (
    "https://magic-mirror-loadingg.pages.dev",
    "https://*.magic-mirror-loadingg.pages.dev",
    "https://loadingg.xyz",
    "https://www.loadingg.xyz",
    "http://127.0.0.1:*",
    "http://localhost:*",
)

_MAX_AUDIO_UPLOAD_BYTES = 10 * 1024 * 1024


def _origin_matches_pattern(origin: str, pattern: str) -> bool:
    orig = origin.strip().rstrip("/")
    pat = pattern.strip().rstrip("/")
    if not orig or not pat:
        return False
    if pat == "*":
        return True
    if orig.lower() == pat.lower():
        return True

    wildcard_port = False
    if pat.endswith(":*"):
        wildcard_port = True
        pat = pat[:-2]

    if "://" not in pat:
        return False
    pat_scheme, pat_netloc = pat.split("://", 1)
    pat_host = pat_netloc.split("/", 1)[0].lower()
    pat_port: Optional[int] = None
    if ":" in pat_host and not pat_host.startswith("["):
        host_part, port_str = pat_host.rsplit(":", 1)
        if port_str.isdigit():
            pat_host = host_part
            pat_port = int(port_str)

    try:
        parsed = urlsplit(orig)
    except ValueError:
        return False

    orig_scheme = (parsed.scheme or "").lower()
    orig_host = (parsed.hostname or "").lower()
    if not orig_scheme or not orig_host:
        return False
    if orig_scheme != pat_scheme.lower():
        return False

    try:
        orig_port = parsed.port
    except ValueError:
        return False

    if not wildcard_port and pat_port is not None and orig_port != pat_port:
        return False
    if not wildcard_port and pat_port is None and orig_port is not None:
        default_port = 443 if orig_scheme == "https" else 80 if orig_scheme == "http" else None
        if orig_port != default_port:
            return False

    if pat_host.startswith("*."):
        suffix = pat_host[1:]  # ".example.com"
        return orig_host.endswith(suffix) and len(orig_host) > len(suffix)
    return orig_host == pat_host


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


class MirrorHttpServer(ThreadingHTTPServer):
    """Threaded HTTP server configured for safe MJPEG/SSE disconnect & shutdown."""

    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(
        self,
        server_address: Tuple[str, int],
        session: LiveMirrorSession,
        static_dir: Optional[Path] = None,
        assets_dir: Optional[Path] = None,
        cors_origins: Optional[Iterable[str]] = None,
    ) -> None:
        self.session = session
        self.static_dir = Path(static_dir) if static_dir is not None else _DEFAULT_STATIC_DIR
        self.assets_dir = Path(assets_dir) if assets_dir is not None else _DEFAULT_ASSETS_DIR
        self.cors_origins: Tuple[str, ...] = (
            tuple(o.strip() for o in cors_origins if isinstance(o, str) and o.strip())
            if cors_origins is not None
            else DEFAULT_CORS_ORIGINS
        )
        super().__init__(server_address, MirrorRequestHandler)


class MirrorRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler for Magic Mirror APIs, MJPEG, SSE, and static frontend files."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server: MirrorHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("%s - %s", self.address_string(), format % args)

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    def _resolve_cors_origin(self) -> Optional[str]:
        origins = getattr(self.server, "cors_origins", DEFAULT_CORS_ORIGINS)
        req_origin = self.headers.get("Origin")
        if not req_origin or not req_origin.strip():
            return "*"
        cleaned = req_origin.strip()
        for pattern in origins:
            if _origin_matches_pattern(cleaned, pattern):
                return cleaned
        return None

    def _send_cors_headers(self) -> None:
        allow_origin = self._resolve_cors_origin()
        if allow_origin is not None:
            self.send_header("Access-Control-Allow-Origin", allow_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Cache-Control")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Vary", "Origin")

    def _send_bytes(
        self,
        status_code: int,
        content_type: str,
        body: bytes,
        *,
        cache_control: str = "no-store",
    ) -> None:
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except _STREAM_DISCONNECT_ERRORS:
            self.close_connection = True

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
        self._send_bytes(status_code, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length_hdr = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 1_048_576:
            raise ValueError("Invalid Content-Length")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite_json)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON request body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _read_binary_body(self, max_bytes: int = _MAX_AUDIO_UPLOAD_BYTES) -> bytes:
        length_hdr = self.headers.get("Content-Length", "").strip()
        if not length_hdr:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > max_bytes:
            raise ValueError("Invalid Content-Length")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Incomplete request body")
        return raw

    # ------------------------------------------------------------------
    # HTTP Methods
    # ------------------------------------------------------------------

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(204)
            self.send_header("Allow", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self._send_cors_headers()
            self.end_headers()
        except _STREAM_DISCONNECT_ERRORS:
            self.close_connection = True

    def do_GET(self) -> None:
        path = urlsplit(self.path).path

        if path == "/api/health":
            self._send_json(200, self.server.session.get_health())
            return

        if path == "/api/state":
            self._send_json(200, self.server.session.get_state_snapshot())
            return

        if path == "/api/video/frame.jpg":
            jpeg = self.server.session.get_latest_jpeg()
            if jpeg is None:
                self._send_json(503, {"ok": False, "error": "No frame captured yet"})
                return
            self._send_bytes(200, "image/jpeg", jpeg, cache_control="no-store")
            return

        if path == "/api/video/stream":
            self._handle_mjpeg_stream()
            return

        if path == "/api/events":
            self._handle_sse_events()
            return

        if path.startswith("/api/"):
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        session = self.server.session

        if path == "/api/mirror/audio":
            try:
                wav_bytes = self._read_binary_body()
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if not hasattr(session, "transcribe_audio_bytes"):
                self._send_json(
                    501,
                    {"ok": False, "error": "Audio upload transcription is not available on this session"},
                )
                return

            try:
                result = session.transcribe_audio_bytes(wav_bytes)
                if isinstance(result, dict):
                    payload = dict(result)
                    payload.setdefault("ok", True)
                    if "state" not in payload:
                        payload["state"] = session.get_state_snapshot()
                else:
                    payload = {
                        "ok": True,
                        "text": result if isinstance(result, str) else "",
                        "state": session.get_state_snapshot(),
                    }
                self._send_json(200, payload)
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                logger.exception("Unhandled POST %s error", path)
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        try:
            if path == "/api/mirror/summon":
                concept = body.get("concept")
                uid = body.get("uid")
                state = session.summon_concept(concept, uid=uid)
                self._send_json(200, {"ok": True, "state": state})
                return

            if path == "/api/mirror/command":
                command = body.get("command")
                state = session.submit_command(command)
                self._send_json(200, {"ok": True, "state": state})
                return

            if path == "/api/mirror/anchor":
                mode = body.get("mode")
                nx = body.get("nx")
                ny = body.get("ny")
                if nx is not None:
                    if isinstance(nx, bool) or not isinstance(nx, (int, float)):
                        raise ValueError("'nx' must be a finite number")
                    nx = float(nx)
                    if not math.isfinite(nx):
                        raise ValueError("'nx' must be finite")
                if ny is not None:
                    if isinstance(ny, bool) or not isinstance(ny, (int, float)):
                        raise ValueError("'ny' must be a finite number")
                    ny = float(ny)
                    if not math.isfinite(ny):
                        raise ValueError("'ny' must be finite")
                state = session.set_anchor(mode, nx=nx, ny=ny)
                self._send_json(200, {"ok": True, "state": state})
                return

            if path == "/api/mirror/clear":
                state = session.clear_visual()
                self._send_json(200, {"ok": True, "state": state})
                return

            if path == "/api/mirror/reset":
                state = session.reset_visual()
                self._send_json(200, {"ok": True, "state": state})
                return

            if path == "/api/mirror/camera":
                enabled = body.get("enabled")
                if not isinstance(enabled, bool):
                    self._send_json(400, {"ok": False, "error": "'enabled' must be a boolean"})
                    return
                state = session.set_camera_enabled(enabled)
                self._send_json(200, {"ok": True, "state": state})
                return

            if path == "/api/mirror/mic":
                enabled = body.get("enabled")
                if not isinstance(enabled, bool):
                    self._send_json(400, {"ok": False, "error": "'enabled' must be a boolean"})
                    return
                mode = body.get("mode")
                if mode is not None and not isinstance(mode, str):
                    self._send_json(400, {"ok": False, "error": "'mode' must be a string"})
                    return
                ptt_active = body.get("ptt_active")
                if ptt_active is not None and not isinstance(ptt_active, bool):
                    self._send_json(400, {"ok": False, "error": "'ptt_active' must be a boolean"})
                    return
                state = session.set_mic_enabled(enabled, mode=mode, ptt_active=ptt_active)
                self._send_json(200, {"ok": True, "state": state})
                return

            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
        except (ValueError, TypeError) as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            logger.exception("Unhandled POST %s error", path)
            self._send_json(500, {"ok": False, "error": str(exc)})

    # ------------------------------------------------------------------
    # Streaming Handlers
    # ------------------------------------------------------------------

    def _handle_mjpeg_stream(self) -> None:
        self.close_connection = True
        session = self.server.session
        session.register_mjpeg_client()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()

            last_seq = -1
            # Emit latest frame immediately if available
            init_seq, initial = session.get_latest_frame_with_seq()
            if initial is not None:
                self._write_mjpeg_part(initial)
                last_seq = init_seq

            while not session.is_stopped:
                if self._client_disconnected():
                    break
                seq, jpeg = session.wait_for_frame(last_seq, timeout=0.5)
                if session.is_stopped:
                    break
                if jpeg is not None and seq != last_seq:
                    self._write_mjpeg_part(jpeg)
                    last_seq = seq
        except _STREAM_DISCONNECT_ERRORS:
            pass
        finally:
            session.unregister_mjpeg_client()
            self.close_connection = True

    def _write_mjpeg_part(self, jpeg: bytes) -> None:
        part = (
            f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            + jpeg
            + b"\r\n"
        )
        self.wfile.write(part)
        self.wfile.flush()

    def _handle_sse_events(self) -> None:
        self.close_connection = True
        session = self.server.session
        sub_q = session.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._send_cors_headers()
            self.end_headers()

            snap_json = json.dumps(
                session.get_state_snapshot(),
                separators=(",", ":"),
                default=str,
            )
            self._write_sse_event("snapshot", snap_json)

            last_hb = time.monotonic()
            while not session.is_stopped:
                if self._client_disconnected():
                    break
                try:
                    item = sub_q.get(timeout=0.25)
                except queue.Empty:
                    now = time.monotonic()
                    if (now - last_hb) >= 10.0:
                        hb = json.dumps({"ts": time.time()}, separators=(",", ":"))
                        self._write_sse_event("heartbeat", hb)
                        last_hb = now
                    continue

                if item is None:
                    break
                event_name, payload_json = item
                self._write_sse_event(event_name, payload_json)
                last_hb = time.monotonic()
        except _STREAM_DISCONNECT_ERRORS:
            pass
        finally:
            session.unsubscribe(sub_q)
            self.close_connection = True

    def _client_disconnected(self) -> bool:
        try:
            sock = self.connection
            if sock is None:
                return True
            readable, _, _ = select.select([sock], [], [], 0.0)
            if readable:
                data = sock.recv(1, socket.MSG_PEEK)
                if not data:
                    return True
        except _STREAM_DISCONNECT_ERRORS:
            return True
        return False

    def _write_sse_event(self, event_name: str, payload_json: str) -> None:
        msg = f"event: {event_name}\ndata: {payload_json}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

    # ------------------------------------------------------------------
    # Static Frontend File Serving
    # ------------------------------------------------------------------

    def _serve_static(self, raw_path: str) -> None:
        decoded = unquote(raw_path).lstrip("/")
        static_root = self.server.static_dir.resolve()
        assets_root = self.server.assets_dir.resolve()

        target: Optional[Path] = None

        if not decoded:
            cand = (static_root / "index.html").resolve()
            if cand.is_file():
                target = cand
        else:
            cand = (static_root / decoded).resolve()
            if cand.is_relative_to(static_root) and cand.is_file():
                target = cand
            elif decoded.startswith("assets/"):
                rel_asset = decoded[len("assets/"):]
                asset_cand = (assets_root / rel_asset).resolve()
                if asset_cand.is_relative_to(assets_root) and asset_cand.is_file():
                    target = asset_cand
            elif "." not in Path(decoded).name:
                # SPA fallback for extensionless routes
                index_cand = (static_root / "index.html").resolve()
                if index_cand.is_file():
                    target = index_cand

        if target is None:
            self._send_json(404, {"ok": False, "error": f"File not found: /{decoded}"})
            return

        try:
            data = target.read_bytes()
        except OSError as exc:
            self._send_json(500, {"ok": False, "error": f"Failed to read static file: {exc}"})
            return

        cache_ctrl = "no-cache" if target.name == "index.html" else "public, max-age=300"
        self._send_bytes(200, _guess_mime(target), data, cache_control=cache_ctrl)
