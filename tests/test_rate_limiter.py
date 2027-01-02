import time

import pytest


def test_token_bucket_rate():
    from brainlayer.pipeline.rate_limiter import TokenBucket

    bucket = TokenBucket(rate_per_sec=10.0, burst=1)

    start = time.monotonic()
    for _ in range(20):
        bucket.acquire()
    elapsed = time.monotonic() - start

    assert elapsed >= 1.9


def test_token_bucket_burst(monkeypatch):
    from types import SimpleNamespace

    from brainlayer.pipeline import rate_limiter

    waits = []
    monkeypatch.setattr(rate_limiter, "time", SimpleNamespace(monotonic=lambda: sum(waits)))
    bucket = rate_limiter.TokenBucket(rate_per_sec=20.0, burst=5)

    def advance(timeout):
        assert not waits, "one refill should suffice"
        waits.append(timeout)

    monkeypatch.setattr(bucket._condition, "wait", advance)
    for _ in range(5):
        bucket.acquire()
    assert waits == []
    bucket.acquire()
    assert waits == [pytest.approx(0.05)]


def test_token_bucket_rejects_non_positive_requests():
    from brainlayer.pipeline.rate_limiter import TokenBucket

    bucket = TokenBucket(rate_per_sec=20.0, burst=5)

    with pytest.raises(ValueError, match="positive"):
        bucket.acquire(0)


def test_token_bucket_rejects_requests_above_burst():
    from brainlayer.pipeline.rate_limiter import TokenBucket

    bucket = TokenBucket(rate_per_sec=20.0, burst=5)

    with pytest.raises(ValueError, match="burst capacity"):
        bucket.acquire(6)
