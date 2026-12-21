from __future__ import annotations

import random
import sys
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _compute_delay(attempt: int, base_delay: float, max_delay: float, retry_after: str | None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after.strip())
            if parsed > 0:
                return min(parsed, max_delay)
        except ValueError:
            pass
    exp = min(base_delay * (2**attempt), max_delay)
    jitter = random.uniform(0.0, min(0.5, exp * 0.25))
    return exp + jitter


def post_json_with_retry(
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 45.0,
    max_retries: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[dict[str, Any], float]:
    """
    POST JSON with exponential backoff on transient HTTP errors (429/5xx) and transport timeouts.
    Returns `(response_json, last_attempt_latency_ms)`.
    Logs only the host/path (never query params or headers) on retries.
    """
    parsed = urlsplit(url)
    safe_target = f"{parsed.netloc}{parsed.path}"

    with httpx.Client(timeout=timeout, transport=transport) as client:
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = client.post(url, json=payload, headers=headers)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    delay = _compute_delay(attempt, base_delay, max_delay, resp.headers.get("Retry-After"))
                    print(
                        f"[retry {attempt + 1}/{max_retries}] HTTP {resp.status_code} from {safe_target} "
                        f"— retrying in {delay:.1f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                return resp.json(), latency_ms
            except httpx.TransportError as exc:
                if attempt >= max_retries:
                    raise
                delay = _compute_delay(attempt, base_delay, max_delay, None)
                print(
                    f"[retry {attempt + 1}/{max_retries}] {type(exc).__name__} from {safe_target} "
                    f"— retrying in {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)

    raise RuntimeError(f"Exhausted retries posting to {safe_target}")
