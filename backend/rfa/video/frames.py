"""Decode a video into BGR frames with ffmpeg (no OpenCV video backend needed). Local only."""
from __future__ import annotations

import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np


class VideoError(Exception):
    pass


def ffmpeg_bin(name: str = "ffmpeg") -> str:
    p = shutil.which(name)
    if not p:
        raise VideoError(f"{name} not found; install it (macOS: brew install ffmpeg)")
    return p


@lru_cache(maxsize=1)
def _hw_methods() -> tuple[str, ...]:
    try:
        r = subprocess.run([ffmpeg_bin(), "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=20)
        return tuple(x.strip() for x in r.stdout.splitlines()[1:] if x.strip())
    except Exception:  # noqa: BLE001
        return ()


def hwaccel() -> list[str]:
    """Hardware video decoding when available (macOS VideoToolbox); RFA_HWACCEL=0 turns it off. ffmpeg falls back to
    software decoding by itself if the hardware can't take a stream."""
    import os  # noqa: PLC0415

    if os.environ.get("RFA_HWACCEL", "1") == "0":
        return []
    return ["-hwaccel", "videotoolbox"] if "videotoolbox" in _hw_methods() else []


def probe(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"video not found: {path}")
    st = path.stat()
    return dict(_probe(str(path), st.st_mtime_ns, st.st_size))


@lru_cache(maxsize=64)
def _probe(p: str, _mtime: int, _size: int) -> dict:
    path = Path(p)
    r = subprocess.run([ffmpeg_bin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise VideoError(f"not a readable video: {r.stderr.strip()[:300]}")
    d = json.loads(r.stdout)
    if not d.get("streams"):
        raise VideoError("file has no video stream")
    st = d["streams"][0]
    num, den = (st.get("r_frame_rate") or "30/1").split("/")
    return {"width": int(st["width"]), "height": int(st["height"]), "fps": float(num) / float(den or 1),
            "duration_s": float(d.get("format", {}).get("duration") or 0.0), "bytes": path.stat().st_size}


def frames(path: Path, fps: float, start: float = 0.0, duration: float | None = None, width: int | None = None,
           height: int | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (video_time_s, bgr_frame) at a fixed sampling rate."""
    info = probe(path)
    w, h = width or info["width"], height or info["height"]
    cmd = [ffmpeg_bin(), "-v", "error", *hwaccel(), "-ss", f"{start:.3f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    vf = f"fps={fps}" + (f",scale={w}:{h}" if (w, h) != (info["width"], info["height"]) else "")
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * 3
    i = 0
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield start + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def frame_at(path: Path, t: float, width: int | None = None, height: int | None = None) -> np.ndarray | None:
    """One frame at time t via a fast seek (decodes from the previous keyframe only)."""
    info = probe(path)
    w, h = width or info["width"], height or info["height"]
    cmd = [ffmpeg_bin(), "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-frames:v", "1"]
    if (w, h) != (info["width"], info["height"]):
        cmd += ["-vf", f"scale={w}:{h}"]
    out = subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, timeout=60).stdout
    return np.frombuffer(out, np.uint8).reshape(h, w, 3) if len(out) == w * h * 3 else None


def frames_at(path: Path, times: list[float], width: int | None = None, height: int | None = None, workers: int = 6) -> list[np.ndarray | None]:
    """frame_at for many times in parallel (each seek is its own ffmpeg process)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(lambda t: frame_at(path, t, width, height), times))
