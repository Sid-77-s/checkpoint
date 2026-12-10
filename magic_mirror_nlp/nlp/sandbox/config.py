import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def get_gemini_api_key():
    """Retrieves the Gemini API key safely from environment variables (deprecated)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    return api_key

# Global configuration constants
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "..", "nlp_schema.json")
RUNTIME_OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "runtime_outputs")
SANDBOX_OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "runtime_outputs")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("DEFAULT_OLLAMA_MODEL", "qwen2.5:3b")

def _ensure_windows_cuda12_dlls() -> bool:
    """Register local CUDA 12 cuBLAS DLL directories if present and verify loadability."""
    if os.name != "nt":
        return True
    import ctypes
    from pathlib import Path

    candidate_dirs = []
    # 1. Python venv nvidia-cublas-cu12 wheel if installed
    venv_site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for sub in ("cublas", "cudnn", "cuda_runtime"):
        p = venv_site / sub / "bin"
        if p.is_dir():
            candidate_dirs.append(p)
    # 2. CUDA_PATH toolkit if installed
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path and (Path(cuda_path) / "bin").is_dir():
        candidate_dirs.append(Path(cuda_path) / "bin")
    # 3. Local Ollama bundled CUDA v12 runtime if present
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        ollama_cuda = Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12"
        if ollama_cuda.is_dir():
            candidate_dirs.append(ollama_cuda)

    cur_path = os.environ.get("PATH", "")
    for d in candidate_dirs:
        d_str = str(d)
        if d_str.lower() not in cur_path.lower():
            os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
            cur_path = os.environ["PATH"]
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d_str)
            except OSError:
                pass

    try:
        ctypes.WinDLL("cublas64_12.dll")
        ctypes.WinDLL("cublasLt64_12.dll")
        return True
    except OSError:
        return False


def _detect_whisper_defaults() -> tuple[str, str]:
    """Select local CUDA compute type when cuBLAS 12 + GPU are genuinely usable, else CPU int8."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0 and _ensure_windows_cuda12_dlls():
            supported = set(ctranslate2.get_supported_compute_types("cuda"))
            for compute_type in ("int8_float16", "float16", "int8"):
                if compute_type in supported:
                    return "cuda", compute_type
    except Exception:
        pass
    return "cpu", "int8"


_AUTO_WHISPER_DEVICE, _AUTO_WHISPER_COMPUTE_TYPE = _detect_whisper_defaults()

DEFAULT_MIC_DEVICE_INDEX = int(os.environ.get("DEFAULT_MIC_DEVICE_INDEX", 1))
DEFAULT_WHISPER_MODEL = os.environ.get("DEFAULT_WHISPER_MODEL", "base.en")
DEFAULT_WHISPER_DEVICE = os.environ.get("DEFAULT_WHISPER_DEVICE", _AUTO_WHISPER_DEVICE)
_DEFAULT_COMPUTE_FOR_DEVICE = (
    "int8" if DEFAULT_WHISPER_DEVICE == "cpu" else _AUTO_WHISPER_COMPUTE_TYPE
)
DEFAULT_WHISPER_COMPUTE_TYPE = os.environ.get(
    "DEFAULT_WHISPER_COMPUTE_TYPE", _DEFAULT_COMPUTE_FOR_DEVICE
)
DEFAULT_WHISPER_PROMPT = os.environ.get(
    "DEFAULT_WHISPER_PROMPT",
    (
        "Magic Mirror AR commands: display, show me, create, visualize, render, "
        "move, put, animate, rotate, spin, bounce, stop, remove, hide, "
        "on my hand, on my head, on the desk. "
        "Concepts: animal, dog, cat, elephant, lion, shark, apple, DNA, oxygen, "
        "atom, molecule, human heart, brain, volcano, Jupiter, solar system, car. "
        "JoJo, Gyro Zeppeli, Steel Ball, Steel Ball Run."
    ),
)

WHISPER_NO_SPEECH_MAX_PROB = float(os.environ.get("WHISPER_NO_SPEECH_MAX_PROB", "0.60"))
WHISPER_MIN_AVG_LOGPROB = float(os.environ.get("WHISPER_MIN_AVG_LOGPROB", "-0.95"))
WHISPER_MAX_COMPRESSION_RATIO = float(os.environ.get("WHISPER_MAX_COMPRESSION_RATIO", "2.2"))
WHISPER_MAX_UTTERANCE_SECONDS = float(os.environ.get("WHISPER_MAX_UTTERANCE_SECONDS", "12.0"))

os.makedirs(RUNTIME_OUTPUTS_DIR, exist_ok=True)
os.makedirs(SANDBOX_OUTPUTS_DIR, exist_ok=True)
