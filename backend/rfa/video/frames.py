"""Decode a video into BGR frames with ffmpeg (no OpenCV video backend needed). Local only."""
from __future__ import annotations

import json
import shutil
import subprocess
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


def probe(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"video not found: {path}")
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
    cmd = [ffmpeg_bin(), "-v", "error", "-ss", f"{start:.3f}", "-i", str(path)]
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
