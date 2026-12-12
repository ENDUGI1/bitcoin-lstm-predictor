"""Telegram transport: payload, error reporting, and never leaking the bot token."""
import logging

import requests

import telegram_client

TOKEN = "123456:SECRET-token"


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def post(self, url, timeout, data):
        self.calls.append((url, data))
        if self.error:
            raise self.error
        return self.response


def test_missing_credentials_send_nothing():
    session = FakeSession(FakeResponse(200))

    sent, status = telegram_client.send_message("", "42", "hi", session=session)

    assert not sent and "not configured" in status
    assert session.calls == []


def test_sends_html_message_to_the_chat():
    session = FakeSession(FakeResponse(200, {"ok": True}))

    sent, _ = telegram_client.send_message(TOKEN, "42", "<b>hi</b>", session=session)

    url, data = session.calls[0]
    assert sent
    assert url == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert data["chat_id"] == "42" and data["text"] == "<b>hi</b>" and data["parse_mode"] == "HTML"


def test_api_error_reports_telegrams_reason():
    session = FakeSession(FakeResponse(400, {"ok": False, "description": "Bad Request: chat not found"}))

    sent, status = telegram_client.send_message(TOKEN, "42", "hi", session=session)

    assert not sent
    assert status == "API Error: 400 Bad Request: chat not found"


def test_api_error_without_json_body():
    sent, status = telegram_client.send_message(TOKEN, "42", "hi", session=FakeSession(FakeResponse(502)))

    assert not sent and status == "API Error: 502"


def test_network_error_never_leaks_the_token(caplog):
    error = requests.ConnectionError(f"Max retries exceeded with url: /bot{TOKEN}/sendMessage")

    with caplog.at_level(logging.DEBUG):
        sent, status = telegram_client.send_message(TOKEN, "42", "hi", session=FakeSession(error=error))

    assert not sent and status == "Network error (ConnectionError)"
    assert TOKEN not in caplog.text and TOKEN not in status
