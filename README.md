# SubShift Live

Real-time English → Hindi subtitle generator. Captures microphone audio, transcribes with OpenAI Whisper, translates with Helsinki-NLP MarianMT, and streams results to a browser UI — all locally, no cloud APIs required.

---

## Prerequisites

- **Python 3.10+**
- **ffmpeg** installed and on your PATH (required by Whisper for audio decoding)
  - Windows: `winget install ffmpeg` or download from https://ffmpeg.org/download.html
  - macOS:   `brew install ffmpeg`
  - Linux:   `sudo apt install ffmpeg`

---

## Install

```bash
pip install -r requirements.txt
```

> **PyAudio on Windows** — if the above fails on PyAudio:
> ```bash
> pip install pipwin
> pipwin install pyaudio
> ```
>
> **PyAudio on macOS** — if install fails:
> ```bash
> brew install portaudio
> pip install pyaudio
> ```
>
> PyAudio is optional. If it can't be installed, the browser's built-in
> `AudioContext` handles mic capture instead — everything still works.

---

## Run

```bash
python run.py
```

`run.py` will:
1. Auto-install any missing packages
2. Start the FastAPI backend on `http://localhost:8000`
3. Open `http://localhost:8000/frontend/index.html` in your browser
4. Print a session summary when you press **Ctrl+C**

---

## Change the Whisper model

```bash
# tiny (fastest, ~39MB), base (default, ~74MB),
# small (~244MB), medium (~769MB), large (~1.5GB)
WHISPER_MODEL=medium python run.py
```

---

## First-run downloads

On the first run, two models are downloaded automatically:

| Model | Size | Purpose |
|---|---|---|
| Whisper `base` | ~74 MB | Speech-to-text |
| `Helsinki-NLP/opus-mt-en-hi` | ~140 MB | English→Hindi translation |

Subsequent runs load from the local cache (no internet needed).

---

## Project structure

```
subshift/
├── backend/
│   ├── main.py          # FastAPI app + WebSocket endpoint
│   ├── stt.py           # Whisper STT engine
│   ├── translator.py    # Helsinki-NLP MarianMT translation
│   ├── srt_writer.py    # SRT file formatter + writer
│   └── audio_stream.py  # PyAudio mic capture (optional)
├── frontend/
│   └── index.html       # Single-file browser UI
├── output/              # Exported SRT files land here
├── requirements.txt
├── run.py               # Entry point
└── README.md
```

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Server + model status |
| `WS` | `/ws/live` | Stream PCM audio in, get JSON segments out |
| `POST` | `/export/srt` | Save session to `output/session_TIMESTAMP.srt` |
| `POST` | `/session/clear` | Reset segment store |
| `GET` | `/frontend/index.html` | Browser UI |

---

## Troubleshooting

**"No module named 'whisper'"** — install with `pip install openai-whisper` (not `whisper`).

**Whisper produces no output** — make sure ffmpeg is on PATH: `ffmpeg -version`.

**Browser shows "Disconnected"** — the backend may still be loading models (can take 20–40 s on first run). Wait and the UI will auto-reconnect.

**CUDA out of memory** — use a smaller model: `WHISPER_MODEL=tiny python run.py`.

**Translation looks garbled** — MarianMT works best on complete sentences. Short fragments or heavy background noise reduce quality.
