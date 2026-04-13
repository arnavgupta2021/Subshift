"""
PyAudio-based microphone capture.
Streams 16kHz mono PCM chunks to a callback.
Falls back gracefully if PyAudio is not installed.
"""
import logging
import math
import queue
import threading
from typing import Callable

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2          # int16 → 2 bytes
CHUNK_DURATION_S = 2.0    # seconds per audio chunk
CHUNK_FRAMES = int(SAMPLE_RATE * CHUNK_DURATION_S)
RMS_SILENCE_THRESHOLD = 0.005   # below this → treat as silence

_pyaudio_available = False
try:
    import pyaudio
    _pyaudio_available = True
except ImportError:
    logger.warning(
        "PyAudio is NOT installed. Microphone capture via Python is disabled. "
        "The frontend will use the browser's AudioContext for mic capture instead."
    )

_stream = None
_pa = None
_capture_thread: threading.Thread | None = None
_stop_event = threading.Event()
_audio_queue: queue.Queue[bytes] = queue.Queue()


def _rms(data: bytes) -> float:
    import struct
    n = len(data) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", data)
    mean_sq = sum(s * s for s in samples) / n
    return math.sqrt(mean_sq) / 32768.0


def _capture_loop(callback: Callable[[bytes], None], stop_event: threading.Event):
    global _pa, _stream
    if not _pyaudio_available:
        logger.error("PyAudio not available; cannot start capture loop.")
        return

    import pyaudio
    _pa = pyaudio.PyAudio()
    try:
        _stream = _pa.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=1024,
        )
        logger.info("PyAudio microphone stream opened.")

        while not stop_event.is_set():
            frames = []
            bytes_needed = CHUNK_FRAMES * SAMPLE_WIDTH
            collected = 0
            while collected < bytes_needed and not stop_event.is_set():
                try:
                    chunk = _stream.read(1024, exception_on_overflow=False)
                    frames.append(chunk)
                    collected += len(chunk)
                except OSError as e:
                    logger.warning(f"PyAudio read error: {e}")
                    break

            if frames:
                audio_chunk = b"".join(frames)
                rms_val = _rms(audio_chunk)
                if rms_val >= RMS_SILENCE_THRESHOLD:
                    callback(audio_chunk)
                else:
                    logger.debug(f"Silence detected (RMS={rms_val:.5f}), skipping chunk.")

    except Exception as e:
        logger.error(f"PyAudio capture error: {e}")
    finally:
        if _stream is not None:
            try:
                _stream.stop_stream()
                _stream.close()
            except Exception:
                pass
        if _pa is not None:
            try:
                _pa.terminate()
            except Exception:
                pass
        logger.info("PyAudio microphone stream closed.")


def start_stream(callback: Callable[[bytes], None]) -> bool:
    """
    Start capturing audio from the microphone.
    Calls callback(audio_bytes) for each non-silent 2-second chunk.
    Returns True if stream started successfully, False if PyAudio unavailable.
    """
    global _capture_thread

    if not _pyaudio_available:
        logger.warning("start_stream() called but PyAudio is not available.")
        return False

    if _capture_thread and _capture_thread.is_alive():
        logger.warning("Capture thread already running.")
        return True

    _stop_event.clear()
    _capture_thread = threading.Thread(
        target=_capture_loop,
        args=(callback, _stop_event),
        daemon=True,
        name="AudioCaptureThread",
    )
    _capture_thread.start()
    logger.info("Audio capture thread started.")
    return True


def stop_stream():
    """Stop the audio capture thread."""
    global _capture_thread
    _stop_event.set()
    if _capture_thread and _capture_thread.is_alive():
        _capture_thread.join(timeout=5.0)
    _capture_thread = None
    logger.info("Audio capture stopped.")


def is_pyaudio_available() -> bool:
    return _pyaudio_available
