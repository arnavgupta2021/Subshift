import os
import time
import logging
import numpy as np
import whisper
import torch

logger = logging.getLogger(__name__)

WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "base")

_model = None
_device = None


def load_model():
    global _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading Whisper model '{WHISPER_MODEL_NAME}' on {_device}...")
    t0 = time.time()
    _model = whisper.load_model(WHISPER_MODEL_NAME, device=_device)
    elapsed = time.time() - t0
    logger.info(f"Whisper model loaded in {elapsed:.2f}s")
    return _model, _device


def get_model():
    global _model, _device
    if _model is None:
        load_model()
    return _model, _device


def transcribe_audio(audio_bytes: bytes) -> list[dict] | None:
    """
    Accept raw PCM 16-bit mono 16kHz audio bytes.
    Returns list of segments: [{text, start, end, confidence}] or None if silent/empty.
    """
    if not audio_bytes or len(audio_bytes) < 3200:  # less than 0.1s of audio
        return None

    model, device = get_model()

    # Convert raw PCM int16 bytes to float32 numpy array in [-1.0, 1.0]
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    # Check RMS — skip near-silent audio
    rms = float(np.sqrt(np.mean(audio_np ** 2)))
    if rms < 0.001:
        logger.debug(f"Skipping silent audio chunk (RMS={rms:.5f})")
        return None

    try:
        result = model.transcribe(
            audio_np,
            language="en",
            word_timestamps=True,
            fp16=(device == "cuda"),
            condition_on_previous_text=False,
        )
    except Exception as e:
        logger.error(f"Whisper transcription error: {e}")
        return None

    segments = []
    for seg in result.get("segments", []):
        text = seg.get("text", "").strip()
        if not text:
            continue

        # Whisper doesn't expose a direct confidence score per segment in the
        # public API, but avg_logprob is a reasonable proxy (higher = better).
        avg_logprob = seg.get("avg_logprob", -1.0)
        # Map avg_logprob (typically -2..0) to a 0-1 confidence
        confidence = float(np.clip((avg_logprob + 1.0) / 1.0, 0.0, 1.0))

        segments.append(
            {
                "text": text,
                "start": float(seg.get("start", 0.0)),
                "end": float(seg.get("end", 0.0)),
                "confidence": round(confidence, 3),
            }
        )

    if not segments:
        return None

    return segments


def get_device() -> str:
    _, device = get_model()
    return device
