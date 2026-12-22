"""Long-running generation jobs that fit an MCP tool call.

Generating a video takes minutes; an assistant's tool call should not hang that
long. Every tool starts a job and waits a short while: if the job finishes in
time the result comes straight back, otherwise the caller gets a *ticket* -
job id, position in the queue, estimated time left - and asks again with
``job_status``. Jobs run one at a time on the GPU (configurable), in order.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Job:
    id: str
    title: str
    estimate_s: float
    status: str = "queued"          # queued | running | done | failed
    created: float = field(default_factory=time.monotonic)
    started: float | None = None
    finished: float | None = None
    result: Any = None
    error: str | None = None
    task: asyncio.Task | None = None

    def public(self, queue_ahead_s: float = 0.0) -> dict:
        out = {"job_id": self.id, "title": self.title, "status": self.status}
        if self.status in ("queued", "running"):
            elapsed = time.monotonic() - self.started if self.started else 0.0
            left = max(1.0, self.estimate_s - elapsed)
            out["eta_s"] = round(left + (queue_ahead_s if self.status == "queued" else 0))
            out["hint"] = "call job_status with this job_id later"
        elif self.status == "done":
            out["result"] = self.result
        else:
            out["error"] = self.error
        return out


class JobManager:
    def __init__(self, gpu_slots: int = 1, default_wait_s: float = 20.0):
        self._gpu = asyncio.Semaphore(gpu_slots)
        self.jobs: dict[str, Job] = {}
        self.default_wait_s = default_wait_s
        self._ids = itertools.count(1)

    def _ahead(self, job: Job) -> float:
        """Estimated seconds of work queued or running before ``job``."""
        total = 0.0
        for j in self.jobs.values():
            if j is job:
                break
            if j.status == "running" and j.started:
                total += max(0.0, j.estimate_s - (time.monotonic() - j.started))
            elif j.status == "queued":
                total += j.estimate_s
        return total

    def submit(self, title: str, work: Callable[[], Awaitable[Any]], estimate_s: float) -> Job:
        job = Job(f"job-{next(self._ids):04d}", title, estimate_s)
        self.jobs[job.id] = job

        async def run():
            async with self._gpu:
                job.status, job.started = "running", time.monotonic()
                try:
                    job.result = await work()
                    job.status = "done"
                except Exception as e:  # surfaced to the caller via job_status
                    job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                finally:
                    job.finished = time.monotonic()

        job.task = asyncio.get_running_loop().create_task(run())
        return job

    async def wait_or_ticket(self, job: Job, wait_s: float | None = None) -> dict:
        with contextlib.suppress(TimeoutError):  # not done yet: hand out a ticket, the job keeps running
            await asyncio.wait_for(asyncio.shield(job.task), wait_s if wait_s is not None else self.default_wait_s)
        return job.public(self._ahead(job))

    def status(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            return {"job_id": job_id, "status": "unknown", "error": "no such job"}
        return job.public(self._ahead(job))
