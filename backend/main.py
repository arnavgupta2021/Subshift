import asyncio
import datetime
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

import stt
import translator
import srt_writer
import audio_stream

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="SubShift Live")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

# ---------------------------------------------------------------------------
# Model loading state — loaded in a background thread so uvicorn starts fast
# ---------------------------------------------------------------------------
_models_ready = False
_models_loading = False
_models_error: str | None = None

_segment_counter = 0
_active_connections: list[WebSocket] = []


def _load_models_background():
    global _models_ready, _models_loading, _models_error
    _models_loading = True
    try:
        logger.info("=== SubShift Live — loading models in background ===")
        t0 = time.time()
        stt.load_model()
        translator.load_model()
        elapsed = time.time() - t0
        logger.info(f"=== All models loaded in {elapsed:.1f}s — ready ===")
        _models_ready = True
    except Exception as e:
        _models_error = str(e)
        logger.error(f"Model loading failed: {e}")
    finally:
        _models_loading = False


@app.on_event("startup")
async def startup_event():
    # Kick off model loading in a daemon thread — server accepts connections immediately
    t = threading.Thread(target=_load_models_background, daemon=True, name="ModelLoader")
    t.start()
    logger.info("Server started. Models loading in background — /health will report when ready.")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    model_name = os.environ.get("WHISPER_MODEL", "base")
    if _models_error:
        return JSONResponse(
            {"status": "error", "error": _models_error, "model": model_name},
            status_code=500,
        )
    if not _models_ready:
        return JSONResponse(
            {"status": "loading", "model": model_name, "device": "unknown"},
            status_code=200,  # 200 so run.py doesn't retry — it just means not ready yet
        )
    device = stt.get_device()
    return {"status": "ok", "model": model_name, "device": device}


# ---------------------------------------------------------------------------
# WebSocket — live transcription + translation
# ---------------------------------------------------------------------------
@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    global _segment_counter
    await websocket.accept()
    _active_connections.append(websocket)
    logger.info(f"WebSocket client connected. Total: {len(_active_connections)}")

    try:
        # If models aren't ready yet, tell the client and wait
        if not _models_ready:
            await websocket.send_json({"type": "status", "message": "Models loading, please wait…"})

        while True:
            try:
                audio_bytes: bytes = await asyncio.wait_for(
                    websocket.receive_bytes(), timeout=30.0
                )
            except asyncio.TimeoutError:
                try:
                    await websocket.send_json({"type": "ping"})
                except Exception:
                    break
                continue

            if not audio_bytes:
                continue

            if not _models_ready:
                await websocket.send_json({"type": "status", "message": "Models still loading…"})
                continue

            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, _process_audio, audio_bytes)

            if result is None:
                await websocket.send_json({"type": "silence"})
                continue

            for segment_data in result:
                await websocket.send_json(segment_data)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected normally.")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        if websocket in _active_connections:
            _active_connections.remove(websocket)
        logger.info(f"WebSocket cleaned up. Remaining: {len(_active_connections)}")


def _process_audio(audio_bytes: bytes) -> list[dict] | None:
    global _segment_counter

    segments = stt.transcribe_audio(audio_bytes)
    if not segments:
        return None

    results = []
    for seg in segments:
        en_text = seg["text"]
        hi_text = translator.translate(en_text)

        _segment_counter += 1
        seg_id = _segment_counter

        record = {
            "type": "segment",
            "segment_id": seg_id,
            "en": en_text,
            "hi": hi_text,
            "confidence": seg["confidence"],
            "start": seg["start"],
            "end": seg["end"],
        }

        srt_writer.add_segment(
            {
                "segment_id": seg_id,
                "en": en_text,
                "hi": hi_text,
                "start": seg["start"],
                "end": seg["end"],
            }
        )

        results.append(record)

    return results


# ---------------------------------------------------------------------------
# Export SRT
# ---------------------------------------------------------------------------
@app.post("/export/srt")
async def export_srt():
    segments = srt_writer.get_segments()
    if not segments:
        return JSONResponse({"error": "No segments to export."}, status_code=400)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_path = str(OUTPUT_DIR / f"session_{timestamp}.srt")

    loop = asyncio.get_event_loop()
    hi_path, bi_path = await loop.run_in_executor(
        None, srt_writer.write_both_srt_files, base_path
    )

    return {
        "status": "ok",
        "hindi_srt": hi_path,
        "bilingual_srt": bi_path,
        "segment_count": len(segments),
    }


# ---------------------------------------------------------------------------
# Download SRT
# ---------------------------------------------------------------------------
@app.get("/download/srt")
async def download_srt():
    srt_files = sorted(OUTPUT_DIR.glob("session_*.srt"))
    srt_files = [f for f in srt_files if "bilingual" not in f.name]
    if not srt_files:
        return JSONResponse({"error": "No SRT files found."}, status_code=404)
    latest = srt_files[-1]
    return FileResponse(
        str(latest),
        media_type="text/plain; charset=utf-8",
        filename=latest.name,
    )


# ---------------------------------------------------------------------------
# Clear session
# ---------------------------------------------------------------------------
@app.post("/session/clear")
async def clear_session():
    global _segment_counter
    srt_writer.clear_segments()
    _segment_counter = 0
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Root redirect
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return RedirectResponse(url="/frontend/index.html")
