"""Single-worker background job runner (the model and simulator are not thread-safe for concurrent heavy use)."""
from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor


class Jobs:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def submit(self, fn, *args) -> str:
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "status": "queued", "progress": 0.0, "message": "queued", "error": None, "result_key": None}
        with self._lock:
            self._jobs[jid] = job

        def progress(msg: str, frac: float):
            job.update(message=msg, progress=round(frac, 3))

        def run():
            job["status"] = "running"
            try:
                job["result_key"] = fn(*args, progress)
                job.update(status="done", progress=1.0, message="done")
            except Exception as e:  # surfaced to the UI verbatim, never swallowed
                job.update(status="error", error=f"{type(e).__name__}: {e}", message="failed")
                job["trace"] = traceback.format_exc()[-1500:]

        self._pool.submit(run)
        return jid

    def get(self, jid: str) -> dict | None:
        j = self._jobs.get(jid)
        return {k: v for k, v in j.items() if k != "trace"} if j else None
