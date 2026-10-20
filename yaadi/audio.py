"""ffmpeg decoding and silence-aware chunking. No pydub (audioop is gone in Python 3.13+)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
MAX_CHUNK_S = 28.0
SEARCH_S = 5.0  # look for a quiet spot in the last N seconds of a window


def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 in [-1, 1] at `sr`."""
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace').strip()}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if audio.size == 0:
        raise RuntimeError("no audio decoded from file")
    return np.clip(audio, -1.0, 1.0)


def _quietest_cut(audio: np.ndarray, lo: int, hi: int, sr: int) -> int:
    """Index in [lo, hi) with the lowest short-time energy (a pause)."""
    frame = int(0.03 * sr)
    seg = audio[lo:hi]
    n = len(seg) // frame
    if n < 2:
        return hi
    energy = (seg[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    # smooth over 3 frames so a single click is not mistaken for speech
    energy = np.convolve(energy, np.ones(3) / 3, mode="same")
    return lo + int(np.argmin(energy)) * frame + frame // 2


def chunk_audio(audio: np.ndarray, sr: int = SAMPLE_RATE,
                max_s: float = MAX_CHUNK_S, search_s: float = SEARCH_S) -> list[np.ndarray]:
    """Split into windows <= max_s, cutting at the quietest point near each window end.
    Falls back to a hard cut at max_s when the window has no usable pause."""
    max_n, search_n = int(max_s * sr), int(search_s * sr)
    if len(audio) <= max_n:
        return [audio]
    chunks, pos = [], 0
    while len(audio) - pos > max_n:
        cut = _quietest_cut(audio, pos + max_n - search_n, pos + max_n, sr)
        chunks.append(audio[pos:cut])
        pos = cut
    chunks.append(audio[pos:])
    return [c for c in chunks if len(c) > int(0.3 * sr)]
