"""Foundation-standard NATS event publisher for Anchor (doc 02)."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import threading
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

log = logging.getLogger(__name__)

_MODULE = "anchor"
_MODULE_VERSION = "3.0.0"
_SCHEMA_VER = "1.0"
_RECONNECT_WAIT_S = 2  # pause between attempts to reach NATS (shortened in tests)
_SUBJECT_PFX = "bastion.events.anchor"


@dataclass
class TraceContext:
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    parent_span_id: str = ""
    tenant_id: str = ""
    user_id: str = ""
    request_id: str = ""


@dataclass
class AnchorEvent:
    event_id: str
    event_type: str
    schema_version: str
    trace_id: str
    span_id: str
    parent_span_id: str
    module: str
    module_version: str
    timestamp: int
    tenant_id: str
    severity: str
    category: str
    user_id: str = ""
    request_id: str = ""
    duration_ms: int = 0
    data: dict[str, Any] = field(default_factory=dict)
    status: str = ""
    action_taken: str = ""


def _new_event(
    tc: TraceContext,
    event_type: str,
    severity: str,
    category: str,
    data: dict[str, Any],
) -> AnchorEvent:
    return AnchorEvent(
        event_id=str(uuid.uuid4()),
        event_type=event_type,
        schema_version=_SCHEMA_VER,
        trace_id=tc.trace_id,
        span_id=tc.span_id,
        parent_span_id=tc.parent_span_id,
        module=_MODULE,
        module_version=_MODULE_VERSION,
        timestamp=time.time_ns(),
        tenant_id=tc.tenant_id,
        user_id=tc.user_id,
        request_id=tc.request_id,
        severity=severity,
        category=category,
        data=data,
    )


def event_embedding_secured(tc: TraceContext, operation: str, noise_magnitude: float, similarity: float) -> AnchorEvent:
    ev = _new_event(tc, "embedding_secured", "info", "security", {
        "operation": operation,
        "noise_magnitude": noise_magnitude,
        "similarity_to_original": similarity,
    })
    ev.status = "secured"
    ev.action_taken = "noise_inject"
    return ev


def event_exception_applied(tc: TraceContext, exception_ids: list[str]) -> AnchorEvent:
    """Emitted when a scoped exception exempted a check, so the audit trail shows every relaxation."""
    ev = _new_event(tc, "exception_applied", "warning", "audit", {"exception_ids": exception_ids})
    ev.status = "passed"
    ev.action_taken = "exception_applied"
    return ev


def event_bias_detected(tc: TraceContext, category: str, score: float) -> AnchorEvent:
    ev = _new_event(tc, "bias_detected", "warning", "security", {
        "bias_category": category,
        "bias_score": score,
    })
    ev.status = "detected"
    ev.action_taken = "flag"
    return ev


def event_response_verified(tc: TraceContext, status: str, bias_score: float) -> AnchorEvent:
    ev = _new_event(tc, "response_verified", "info", "security", {
        "verify_status": status,
        "bias_score": bias_score,
    })
    ev.status = status.lower()
    ev.action_taken = "verify"
    return ev


def event_anomaly_detected(tc: TraceContext, anomaly_type: str, score: float) -> AnchorEvent:
    ev = _new_event(tc, "anomaly_detected", "warning", "security", {
        "anomaly_type": anomaly_type,
        "score": score,
    })
    ev.status = "detected"
    ev.action_taken = "flag"
    return ev


def event_batch_secured(tc: TraceContext, item_count: int, avg_noise: float) -> AnchorEvent:
    """Emitted after a batch of embeddings is noise-injected (SRS doc 22 lineage)."""
    ev = _new_event(tc, "batch_secured", "info", "security", {
        "item_count": item_count,
        "avg_noise_magnitude": avg_noise,
    })
    ev.status = "secured"
    ev.action_taken = "batch_noise_inject"
    return ev


def event_quality_estimated(tc: TraceContext, sigma: float, recall: float, status: str) -> AnchorEvent:
    """Emitted after a quality/recall estimate is produced (SRS doc 22 lineage)."""
    ev = _new_event(tc, "quality_estimated", "info", "operational", {
        "noise_sigma": sigma,
        "estimated_recall": recall,
    })
    ev.status = status
    ev.action_taken = "quality_estimate"
    return ev


def event_embedding_analyzed(tc: TraceContext, context_sim: float, grounding: float) -> AnchorEvent:
    """Emitted after an embedding analysis (context similarity, grounding) (SRS doc 22 lineage)."""
    ev = _new_event(tc, "embedding_analyzed", "info", "security", {
        "context_similarity": context_sim,
        "grounding_score": grounding,
    })
    ev.status = "analyzed"
    ev.action_taken = "embedding_analysis"
    return ev


def event_drift_checked(tc: TraceContext, drift_detected: bool, score: float) -> AnchorEvent:
    """Emitted after a drift detection check (SRS doc 22 lineage)."""
    sev = "warning" if drift_detected else "info"
    ev = _new_event(tc, "drift_checked", sev, "security", {
        "drift_detected": drift_detected,
        "drift_score": score,
    })
    ev.status = "drift_detected" if drift_detected else "stable"
    ev.action_taken = "drift_check"
    return ev


class Publisher:
    """Thread-safe async NATS publisher. Fire-and-forget; never blocks callers."""

    def __init__(self, nats_url: str) -> None:
        self._url = nats_url
        self._nc = None
        self._connecting = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        if nats_url:
            self._start()

    def _start(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="anchor-nats")
        self._thread.start()
        self._connecting = asyncio.run_coroutine_threadsafe(self._connect(), self._loop)

    async def _connect(self) -> None:
        try:
            import nats

            # nats-py accepts only coroutine functions as callbacks and refuses to connect otherwise.
            async def on_error(exc: Exception) -> None:
                log.warning("[anchor-events] nats error: %s", exc)

            self._nc = await nats.connect(
                self._url,
                # Keep trying for as long as the process runs, including the first connection (connect()
                # does not return until it succeeds): giving up would silence events until a restart.
                max_reconnect_attempts=-1,
                reconnect_time_wait=_RECONNECT_WAIT_S,
                error_cb=on_error,
            )
        except Exception as exc:
            log.warning("[anchor-events] nats unavailable (%s), events disabled", exc)

    def publish(self, ev: AnchorEvent) -> None:
        if not self._loop or not self._nc:
            return
        asyncio.run_coroutine_threadsafe(self._publish(ev), self._loop)

    async def _publish(self, ev: AnchorEvent) -> None:
        if not self._nc:
            return
        try:
            subject = f"{_SUBJECT_PFX}.{ev.event_type}"
            payload = json.dumps(asdict(ev)).encode()
            await self._nc.publish(subject, payload)
        except Exception as exc:
            log.debug("[anchor-events] publish failed: %s", exc)

    def close(self) -> None:
        if not self._loop:
            return
        if self._nc:
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        elif self._connecting:
            self._connecting.cancel()  # still waiting for the first connection

    async def _shutdown(self) -> None:
        try:
            # Draining needs a connection; without one, just stop retrying.
            if self._nc.is_connected:
                await self._nc.drain()
            else:
                await self._nc.close()
        except Exception as exc:
            log.debug("[anchor-events] close failed: %s", exc)
