import os
import textwrap
import logging
from datetime import timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_CHARS_PER_LINE = 42

_segments: list[dict] = []


def add_segment(segment: dict):
    """Append a translated segment to the in-memory store."""
    _segments.append(segment)


def clear_segments():
    _segments.clear()


def get_segments() -> list[dict]:
    return list(_segments)


def _seconds_to_srt_time(seconds: float) -> str:
    """Convert float seconds to SRT timestamp: HH:MM:SS,mmm"""
    td = timedelta(seconds=max(0.0, seconds))
    total_seconds = int(td.total_seconds())
    millis = int((td.total_seconds() - total_seconds) * 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _wrap_text(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> str:
    """Wrap text intelligently to max_chars per line."""
    if len(text) <= max_chars:
        return text
    lines = textwrap.wrap(text, width=max_chars, break_long_words=False, break_on_hyphens=True)
    return "\n".join(lines) if lines else text


def write_srt(filepath: str, bilingual: bool = False) -> str:
    """
    Write SRT file from accumulated segments.
    If bilingual=True, each subtitle block has EN on line 1 and HI on line 2.
    Returns the filepath written.
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        for i, seg in enumerate(_segments, start=1):
            start_ts = _seconds_to_srt_time(seg.get("start", 0.0))
            end_ts = _seconds_to_srt_time(seg.get("end", 0.0))

            f.write(f"{i}\n")
            f.write(f"{start_ts} --> {end_ts}\n")

            if bilingual:
                en_wrapped = _wrap_text(seg.get("en", ""), MAX_CHARS_PER_LINE)
                hi_wrapped = _wrap_text(seg.get("hi", ""), MAX_CHARS_PER_LINE)
                f.write(f"{en_wrapped}\n")
                f.write(f"{hi_wrapped}\n")
            else:
                hi_wrapped = _wrap_text(seg.get("hi", seg.get("en", "")), MAX_CHARS_PER_LINE)
                f.write(f"{hi_wrapped}\n")

            f.write("\n")

    logger.info(f"SRT written: {filepath} ({len(_segments)} segments)")
    return filepath


def write_both_srt_files(base_filepath: str) -> tuple[str, str]:
    """Write both Hindi-only and bilingual SRT files."""
    hi_path = base_filepath
    bi_path = base_filepath.replace(".srt", "_bilingual.srt")
    write_srt(hi_path, bilingual=False)
    write_srt(bi_path, bilingual=True)
    return hi_path, bi_path
