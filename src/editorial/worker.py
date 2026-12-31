"""Durable job loop. One process, one lease per job, no silent retries."""

from __future__ import annotations

import asyncio
import contextlib
import time

from .config import Settings
from .models import PostState
from .orchestrator import Orchestrator
from .providers import llm
from .store import Store

# How often the loop looks for approved social ideas past their window.
EXPIRY_SWEEP_SECONDS = 3600


class Worker:
    def __init__(self, *, store: Store, settings: Settings, orchestrator: Orchestrator):
        self.store = store
        self.settings = settings
        self.orchestrator = orchestrator
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._last_sweep: float | None = None

    def run_once(self) -> bool:
        """Claim and run one job. Returns True when a job was processed."""
        self.store.recover_leases()
        job = self.store.claim_job(
            self.settings.worker_lease_seconds,
            min_lease_per_locale_seconds=llm.call_wall_seconds(
                float(
                    getattr(
                        self.settings,
                        "llm_timeout_seconds",
                        llm.DEFAULT_TIMEOUT_SECONDS,
                    )
                )
            ),
        )
        if job is None:
            return False
        post_id = str(job["post_id"])
        try:
            post = self.orchestrator.run(post_id)
        except Exception as exc:  # noqa: BLE001 - never kill the loop
            self.store.fail_job(str(job["id"]), f"{type(exc).__name__}: {exc}")
            return True
        if post.state == PostState.FAILED and int(job["attempts"]) < self.settings.max_attempts:
            reason = post.error or "failed"
            post.state = PostState.QUEUED
            post.error = ""
            self.store.update_post(post)
            delay = min(60, 5 * int(job["attempts"]))
            self.store.retry_job(str(job["id"]), reason, delay)
            return True
        self.store.finish_job(str(job["id"]))
        return True

    async def _loop(self) -> None:
        self.store.recover_leases()
        while not self._stop.is_set():
            if self._last_sweep is None or time.monotonic() - self._last_sweep >= EXPIRY_SWEEP_SECONDS:
                self._last_sweep = time.monotonic()
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self.orchestrator.expire_stale_social)
            try:
                worked = await asyncio.to_thread(self.run_once)
            except Exception:  # noqa: BLE001
                worked = False
            if not worked:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        self._stop.wait(), timeout=self.settings.worker_poll_seconds
                    )

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
