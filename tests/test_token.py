"""Unit tests for timed access-link signing, verification, and rate limiting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from link_token import check_rate_limit, create_token, format_beijing_time, verify_token


class TestLinkToken(unittest.TestCase):
    """Tests for link_token.py (HMAC-SHA256 signing, expiry, tampering, rate limit)."""

    SECRET = "a" * 64
    BASE_NOW = 1765339200.0  # 2025-12-10 12:00:00 UTC+8

    def test_valid_secret_and_unexpired_token(self) -> None:
        tok, exp = create_token(self.SECRET, hours=12.0, label="XIANYU-001", now=self.BASE_NOW)
        valid, parsed_exp = verify_token(tok, self.SECRET, now=self.BASE_NOW + 60)
        self.assertTrue(valid)
        self.assertEqual(parsed_exp, exp)
        self.assertEqual(exp, int(self.BASE_NOW + 12 * 3600))

    def test_expired_token_rejected(self) -> None:
        tok, exp = create_token(self.SECRET, hours=12.0, label="XIANYU-002", now=self.BASE_NOW)
        self.assertEqual(verify_token(tok, self.SECRET, now=float(exp)), (False, None))
        self.assertEqual(verify_token(tok, self.SECRET, now=float(exp + 1)), (False, None))

        zero_tok, _ = create_token(self.SECRET, hours=0.0, now=self.BASE_NOW)
        self.assertEqual(verify_token(zero_tok, self.SECRET, now=self.BASE_NOW), (False, None))

    def test_tampered_payload_rejected(self) -> None:
        tok, _ = create_token(self.SECRET, hours=12.0, label="XIANYU-003", now=self.BASE_NOW)
        b64_payload, sig = tok.split(".", 1)
        flipped = ("A" if b64_payload[0] != "A" else "B") + b64_payload[1:]
        self.assertEqual(verify_token(f"{flipped}.{sig}", self.SECRET, now=self.BASE_NOW), (False, None))

    def test_tampered_signature_rejected(self) -> None:
        tok, _ = create_token(self.SECRET, hours=12.0, label="XIANYU-004", now=self.BASE_NOW)
        b64_payload, sig = tok.split(".", 1)
        flipped_sig = ("0" if sig[0] != "0" else "1") + sig[1:]
        self.assertEqual(verify_token(f"{b64_payload}.{flipped_sig}", self.SECRET, now=self.BASE_NOW), (False, None))

    def test_wrong_or_empty_secret_rejected(self) -> None:
        tok, _ = create_token(self.SECRET, hours=12.0, now=self.BASE_NOW)
        self.assertEqual(verify_token(tok, "b" * 64, now=self.BASE_NOW), (False, None))
        self.assertEqual(verify_token(tok, "", now=self.BASE_NOW), (False, None))
        self.assertEqual(verify_token(tok, None, now=self.BASE_NOW), (False, None))

        with self.assertRaises(ValueError):
            create_token("", hours=12.0)

    def test_empty_or_malformed_token_rejected_safely(self) -> None:
        for bad in (None, "", "abc", "a.b.c", ".sig", "payload.", "!!!notbase64!!!." + "0" * 64):
            self.assertEqual(verify_token(bad, self.SECRET, now=self.BASE_NOW), (False, None))

    def test_rate_limit_blocks_61st_call_and_recovers_next_window(self) -> None:
        tok, _ = create_token(self.SECRET, hours=12.0, label="RATE-TEST", now=self.BASE_NOW)
        store: dict[str, list[float]] = {}

        for i in range(60):
            allowed = check_rate_limit(tok, now=self.BASE_NOW + i, limit=60, window_seconds=3600, store=store)
            self.assertTrue(allowed, msg=f"Call {i + 1} should be allowed")

        # 61st call within the same 1-hour window is blocked
        self.assertFalse(
            check_rate_limit(tok, now=self.BASE_NOW + 120, limit=60, window_seconds=3600, store=store)
        )

        # After 1 hour elapses past the earlier window, calls recover
        self.assertTrue(
            check_rate_limit(tok, now=self.BASE_NOW + 3660, limit=60, window_seconds=3600, store=store)
        )

    def test_rate_limit_evicts_stale_keys_above_threshold(self) -> None:
        store: dict[str, list[float]] = {}
        for i in range(5):
            check_rate_limit(f"old-tok-{i}", now=self.BASE_NOW, store=store, cleanup_threshold=3)
        self.assertEqual(len(store), 5)

        # After window expires, a new call above cleanup_threshold evicts all 5 stale keys
        check_rate_limit("fresh-tok", now=self.BASE_NOW + 4000, store=store, cleanup_threshold=3)
        self.assertEqual(len(store), 1)

    def test_format_beijing_time(self) -> None:
        # 2026-12-10 09:30:00 UTC+8 == 2026-12-10 01:30:00 UTC
        ts = 1796866200
        self.assertEqual(format_beijing_time(ts), "12月10日 09:30")


if __name__ == "__main__":
    unittest.main()
