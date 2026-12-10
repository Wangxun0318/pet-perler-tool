"""Timed access-link signing, verification, and rolling-window rate limiting.

This module is strictly UI-agnostic (must NOT import streamlit) and uses only
the Python standard library so it can be shared by app.py, CLI scripts, and tests.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import time

BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_LINK_HOURS: float = 12.0
RATE_LIMIT_MAX_CALLS: int = 60
RATE_LIMIT_WINDOW_SECONDS: int = 3600
RATE_LIMIT_CLEANUP_THRESHOLD: int = 500

# In-memory rolling-window rate-limit store keyed by sha256(token)
_RATE_LIMIT_STORE: dict[str, list[float]] = {}


def create_token(
    secret: str,
    hours: float = DEFAULT_LINK_HOURS,
    label: str = "",
    now: float | None = None,
) -> tuple[str, int]:
    """Create an HMAC-SHA256 signed token with an expiration timestamp.

    Payload format: ``"{exp}:{label}"`` encoded as URL-safe base64 (unpadded),
    followed by ``"."`` and the full hex HMAC-SHA256 digest.

    Args:
        secret: Non-empty signing secret.
        hours: Validity duration in hours (default 12.0).
        label: Optional order label for bookkeeping (not used for auth).
        now: Optional Unix timestamp override for deterministic testing.

    Returns:
        Tuple of ``(token, exp_unix_seconds)``.

    Raises:
        ValueError: If ``secret`` is empty.
    """
    if not secret:
        raise ValueError("PERLER_LINK_SECRET 不能为空")

    base_ts = time.time() if now is None else float(now)
    exp = int(base_ts + float(hours) * 3600.0)
    payload = f"{exp}:{label}"
    payload_bytes = payload.encode("utf-8")

    b64_payload = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return f"{b64_payload}.{sig}", exp


def verify_token(
    token: str | None,
    secret: str | None,
    now: float | None = None,
) -> tuple[bool, int | None]:
    """Verify a signed link token and check expiration.

    Any failure (missing secret, missing/malformed token, bad base64, signature
    mismatch, or expired timestamp) uniformly returns ``(False, None)``.

    Args:
        token: Token string from URL query parameter.
        secret: Signing secret from environment. Empty secret always fails closed.
        now: Optional Unix timestamp override for deterministic testing.

    Returns:
        Tuple of ``(is_valid, exp_unix_seconds_or_None)``.
    """
    if not secret or not token or not isinstance(token, str):
        return False, None

    if "." not in token:
        return False, None

    parts = token.split(".")
    if len(parts) != 2:
        return False, None
    b64_payload, sig = parts
    if not b64_payload or not sig:
        return False, None

    try:
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        payload_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = payload_bytes.decode("utf-8")
    except Exception:
        return False, None

    expected_sig = hmac.new(
        secret.encode("utf-8"),
        payload_bytes,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return False, None

    if ":" not in payload:
        return False, None
    exp_str, _ = payload.split(":", 1)
    try:
        exp = int(exp_str)
    except ValueError:
        return False, None

    now_ts = time.time() if now is None else float(now)
    if now_ts >= exp:
        return False, None

    return True, exp


def format_beijing_time(exp: int) -> str:
    """Format a Unix timestamp in Beijing time (UTC+8), e.g. '12月10日 09:30'."""
    dt = datetime.fromtimestamp(int(exp), tz=BEIJING_TZ)
    return f"{dt.month}月{dt.day}日 {dt:%H:%M}"


def check_rate_limit(
    token: str,
    now: float | None = None,
    limit: int = RATE_LIMIT_MAX_CALLS,
    window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    store: dict[str, list[float]] | None = None,
    cleanup_threshold: int = RATE_LIMIT_CLEANUP_THRESHOLD,
) -> bool:
    """Check and record a generation attempt under a rolling-window rate limit.

    Keyed by ``sha256(token)`` so raw tokens are not retained in memory. When
    the store exceeds ``cleanup_threshold`` keys, stale keys with no timestamps
    inside the active window are lazily evicted.

    Args:
        token: Validated token string.
        now: Optional Unix timestamp override for testing.
        limit: Maximum allowed calls within ``window_seconds`` (default 60).
        window_seconds: Rolling window length in seconds (default 3600).
        store: Optional external dict for isolated testing.
        cleanup_threshold: Key count above which stale keys are pruned (default 500).

    Returns:
        True if the call is allowed (and recorded), False if rate-limited.
    """
    target_store = _RATE_LIMIT_STORE if store is None else store
    ts = time.time() if now is None else float(now)
    cutoff = ts - float(window_seconds)

    if len(target_store) > cleanup_threshold:
        stale_keys = [
            key
            for key, stamps in target_store.items()
            if not any(t > cutoff for t in stamps)
        ]
        for key in stale_keys:
            target_store.pop(key, None)

    token_key = hashlib.sha256(token.encode("utf-8")).hexdigest()
    recent = [t for t in target_store.get(token_key, []) if t > cutoff]
    if len(recent) >= limit:
        target_store[token_key] = recent
        return False

    recent.append(ts)
    target_store[token_key] = recent
    return True
