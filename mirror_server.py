"""
mirror_server.py — Magic Mirror Full-Stack Backend Entrypoint.

Starts the real local Magic Mirror pipeline (Camera, SceneBuilder, Whisper ASR,
FastProcessor/QwenExtractor, MultimodalRuntime, GenerationEngine/SoftwareRenderer3D)
and serves the REST / MJPEG / SSE API + built frontend on http://127.0.0.1:8765.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent
_VIS_SRC = _ROOT / "MagicMirror_Visualisation"
_NLP_SANDBOX = _ROOT / "magic_mirror_nlp" / "nlp" / "sandbox"
_NLP_PARENT = _ROOT / "magic_mirror_nlp" / "nlp"

for _p in (str(_ROOT), str(_VIS_SRC), str(_NLP_SANDBOX), str(_NLP_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import DEFAULT_MIC_DEVICE_INDEX, DEFAULT_OLLAMA_MODEL
from integration.web.server import MirrorHttpServer
from integration.web.session import LiveMirrorSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mirror_server")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Magic Mirror — Full-Stack Web Backend Server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    p.add_argument("--port", type=int, default=8765, help="Bind port")
    p.add_argument("--device", type=int, default=0, help="Camera device index")
    p.add_argument("--backend", choices=["dshow", "msmf", "any"], default="dshow", help="OpenCV camera backend")
    p.add_argument(
        "--mic-device",
        type=int,
        default=DEFAULT_MIC_DEVICE_INDEX,
        dest="mic_device",
        help="Microphone device index",
    )
    p.add_argument("--model", type=str, default=DEFAULT_OLLAMA_MODEL, help="Ollama model name for QwenExtractor")
    p.add_argument(
        "--cors-origins",
        type=str,
        default=None,
        dest="cors_origins",
        help="Comma-separated allowed CORS origins (defaults to Magic Mirror web origins)",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        dest="no_browser",
        help="Do not automatically open the browser",
    )
    return p.parse_args(argv)


def run_server(args: argparse.Namespace) -> int:
    session = LiveMirrorSession(
        device=args.device,
        backend_str=args.backend,
        mic_device=args.mic_device,
        model_name=args.model,
        auto_start_hardware=True,
    )
    server: Optional[MirrorHttpServer] = None
    shutdown_once = threading.Event()

    def _shutdown_signal_handler(signum, _frame) -> None:
        if not shutdown_once.is_set():
            shutdown_once.set()
            if server is not None:
                threading.Thread(target=server.shutdown, daemon=True).start()
            elif signum == signal.SIGINT:
                raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _shutdown_signal_handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _shutdown_signal_handler)

    try:
        logger.info(
            "Starting Magic Mirror session (camera=%d/%s, mic=%d, ollama=%s)…",
            args.device,
            args.backend,
            args.mic_device,
            args.model,
        )
        session.start()

        raw_cors = getattr(args, "cors_origins", None)
        cors_origins = (
            [origin.strip() for origin in raw_cors.split(",") if origin.strip()]
            if isinstance(raw_cors, str) and raw_cors.strip()
            else None
        )
        server = MirrorHttpServer(
            (args.host, args.port),
            session=session,
            cors_origins=cors_origins,
        )
        url = f"http://{args.host}:{args.port}/"
        print("=" * 60)
        print("  Magic Mirror Web Backend Listening")
        print(f"  URL: {url}")
        print("  Press Ctrl+C to stop.")
        print("=" * 60)

        if not args.no_browser:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()

        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except OSError as exc:
        logger.error("Server bind/socket failure on %s:%s: %s", args.host, args.port, exc)
        return 1
    except Exception as exc:
        logger.error("Magic Mirror startup failure: %s", exc)
        return 1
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
        logger.info("Magic Mirror server shutdown complete.")

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    return run_server(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
