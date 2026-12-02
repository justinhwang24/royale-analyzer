"""(Re)build backend/rfa/video/assets/clock_digits.npz from frames whose clock you have read yourself.

usage: python scripts/build_clock_templates.py VIDEO 5.3=2:53 6.3=2:52 ...   (video time in seconds = clock text)
Pick frames that together show all ten digits.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from rfa.video.clock import build_templates  # noqa: E402
from rfa.video.frames import frames, probe  # noqa: E402
from rfa.video.layout import Layout  # noqa: E402
from rfa.video.scan import calibrate  # noqa: E402

video = Path(sys.argv[1])
pairs = [a.split("=") for a in sys.argv[2:]]
info = probe(video)
lay = calibrate(video, info)
samples = []
for t, text in pairs:
    _, f = next(frames(video, 1, start=float(t), duration=0.5))
    x1, y1, x2, y2 = lay.clock_box()
    samples.append((f[y1:y2, x1:x2], text))
print(build_templates(samples))
