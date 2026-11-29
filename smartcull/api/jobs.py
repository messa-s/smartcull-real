"""Background jobs (analysis, export) with progress + cancel, so the UI stays responsive."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Callable

from .. import log as _log
from .. import schemas as S

log = _log.get("jobs")


class JobManager:
    def __init__(self):
        self.jobs: dict[str, S.Job] = {}
        self.cancel: dict[str, threading.Event] = {}
        self.lock = threading.Lock()

    def running(self, kind: str) -> bool:
        return any(j.kind == kind and j.state == "running" for j in self.jobs.values())

    def submit(self, kind: str, fn: Callable) -> S.Job:
        """fn(progress, cancelled) -> dict result"""
        job = S.Job(id=uuid.uuid4().hex[:10], kind=kind)
        ev = threading.Event()
        with self.lock:
            self.jobs[job.id], self.cancel[job.id] = job, ev

        def progress(done: int, total: int, msg: str = ""):
            job.done, job.total, job.message = done, total, msg

        def run():
            t = time.perf_counter()
            log.info("Job %s [%s] started", job.id, kind)
            try:
                job.result = fn(progress, ev.is_set)
                job.state = "cancelled" if ev.is_set() else "done"
                log.info("Job %s [%s] %s in %.1fs", job.id, kind, job.state, time.perf_counter() - t)
            except Exception as e:                      # surfaced to the UI
                job.state, job.error = "error", f"{type(e).__name__}: {e}"
                log.exception("Job %s [%s] failed", job.id, kind)

        threading.Thread(target=run, daemon=True, name=f"job-{kind}").start()
        return job

    def get(self, job_id: str) -> S.Job:
        return self.jobs[job_id]

    def stop(self, job_id: str) -> None:
        log.info("Job %s: cancel requested", job_id)
        self.cancel[job_id].set()

    def latest(self) -> list[S.Job]:
        return list(self.jobs.values())[-10:]
