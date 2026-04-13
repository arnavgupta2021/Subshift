"""
SubShift Live — single entry point.
Checks dependencies, starts the FastAPI backend, and opens the browser.
"""
import importlib
import os
import subprocess
import sys
import time
import threading
import webbrowser
from pathlib import Path

REQUIRED_PACKAGES = [
    ("fastapi",          "fastapi>=0.110.0"),
    ("uvicorn",          "uvicorn[standard]>=0.29.0"),
    ("whisper",          "openai-whisper>=20231117"),
    ("transformers",     "transformers>=4.38.0"),
    ("torch",            "torch>=2.2.0"),
    ("numpy",            "numpy>=1.26.0"),
    ("scipy",            "scipy>=1.12.0"),
    ("pysrt",            "pysrt>=1.1.2"),
    ("multipart",        "python-multipart>=0.0.9"),
    ("speech_recognition", "SpeechRecognition>=3.10.0"),
    ("sentencepiece",    "sentencepiece>=0.1.99"),
]

OPTIONAL_PACKAGES = [
    ("pyaudio", "PyAudio>=0.2.14"),
]

HOST = "127.0.0.1"
PORT = 8000
HEALTH_URL = f"http://{HOST}:{PORT}/health"
FRONTEND_URL = f"http://{HOST}:{PORT}/frontend/index.html"


def check_and_install():
    missing = []
    for module, pip_spec in REQUIRED_PACKAGES:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(pip_spec)

    if missing:
        print(f"\n[SubShift] Installing {len(missing)} missing package(s)…")
        for pkg in missing:
            print(f"  pip install {pkg}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install"] + missing,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        print("[SubShift] Dependencies installed.\n")

    # Optional: PyAudio
    for module, pip_spec in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(module)
        except ImportError:
            print(
                f"[SubShift] WARNING: '{module}' is not installed.\n"
                f"  Python-side mic capture is disabled.\n"
                f"  The browser's AudioContext will handle mic capture instead.\n"
                f"  To enable Python capture: pip install {pip_spec}\n"
                f"  Windows: pip install pipwin && pipwin install pyaudio\n"
                f"  macOS:   brew install portaudio && pip install pyaudio\n"
            )


def wait_for_server(max_wait: float = 60.0) -> bool:
    """Wait until the server responds on /health (models may still be loading)."""
    import urllib.request

    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=2) as resp:
                if resp.status == 200:
                    return True  # server is up (models may still be loading in background)
        except Exception:
            pass
        time.sleep(0.5)
    return False


def start_server():
    backend_dir = Path(__file__).parent / "backend"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend_dir)

    import uvicorn

    # Run uvicorn in the same process but a daemon thread so Ctrl+C propagates
    def _run():
        uvicorn.run(
            "main:app",
            host=HOST,
            port=PORT,
            reload=False,
            app_dir=str(backend_dir),
            log_level="info",
        )

    t = threading.Thread(target=_run, daemon=True, name="UvicornThread")
    t.start()
    return t


def print_summary():
    # Import srt_writer from the backend to get segment count
    backend_dir = str(Path(__file__).parent / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    try:
        import srt_writer
        segments = srt_writer.get_segments()
        seg_count = len(segments)
        # Find latest SRT
        output_dir = Path(__file__).parent / "output"
        srt_files = sorted(output_dir.glob("session_*.srt"))
        srt_files = [f for f in srt_files if "bilingual" not in f.name]
        srt_path = str(srt_files[-1]) if srt_files else "(none exported)"
    except Exception:
        seg_count = "?"
        srt_path = "(unavailable)"

    print("\n" + "─" * 52)
    print("  SubShift Live — Session Summary")
    print("─" * 52)
    print(f"  Segments translated : {seg_count}")
    print(f"  Latest SRT output   : {srt_path}")
    print("─" * 52 + "\n")


def main():
    print("\n" + "═" * 52)
    print("  SubShift Live  —  English → Hindi Subtitles")
    print("═" * 52 + "\n")

    print("[1/4] Checking dependencies…")
    check_and_install()

    print("[2/4] Starting backend server…")
    server_thread = start_server()

    print("[3/4] Waiting for server to be ready…")
    if not wait_for_server():
        print("[ERROR] Server did not start within 30 seconds. Check for errors above.")
        sys.exit(1)

    print(f"[4/4] Server ready at http://{HOST}:{PORT}")
    print(f"      Opening browser → {FRONTEND_URL}\n")
    webbrowser.open(FRONTEND_URL)

    print("Press Ctrl+C to stop.\n")
    try:
        server_thread.join()
    except KeyboardInterrupt:
        print("\n[SubShift] Shutting down…")
        print_summary()
        sys.exit(0)


if __name__ == "__main__":
    main()
