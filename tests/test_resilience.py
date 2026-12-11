"""Failure handling: every outage must degrade to a readable reason, never a crash."""
import pytest
import requests

import market_intel as mi


def _http_error(code):
    resp = requests.Response()
    resp.status_code = code
    return requests.exceptions.HTTPError(response=resp)


@pytest.mark.parametrize("error, reason", [
    (_http_error(451), "blocked in this region (HTTP 451)"),
    (_http_error(403), "blocked in this region (HTTP 403)"),
    (_http_error(429), "rate-limited (HTTP 429)"),
    (_http_error(500), "HTTP 500"),
    (requests.exceptions.ConnectTimeout(), "timed out"),
    (requests.exceptions.ConnectionError(), "unreachable from this network"),
    (ValueError("bad payload"), "ValueError: bad payload"),
])
def test_describe_error(error, reason):
    assert mi.describe_error(error) == reason


def test_safe_returns_value_or_reason():
    assert mi.safe(lambda: 42) == (42, None)

    def boom():
        raise requests.exceptions.ConnectionError()

    assert mi.safe(boom) == (None, "unreachable from this network")


def test_run_parallel_isolates_failures():
    def fail():
        raise _http_error(403)

    out = mi.run_parallel({"ok": lambda: "data", "blocked": fail})

    assert out["ok"] == ("data", None)
    assert out["blocked"] == (None, "blocked in this region (HTTP 403)")


def test_run_parallel_with_no_tasks():
    assert mi.run_parallel({}) == {}
