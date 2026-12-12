"""Send Telegram messages through the Bot API.

The only network code for notifications. Callers build the text (see
``briefing``) and pass the credentials in; nothing here reads config, secrets
or Streamlit state.
"""
from __future__ import annotations

import logging

import requests

logger = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
TIMEOUT = 10


def _description(response) -> str:
    try:
        return str(response.json().get("description", ""))
    except ValueError:
        return ""


def send_message(bot_token: str, chat_id: str, text: str, session=None,
                 timeout: float = TIMEOUT) -> tuple[bool, str]:
    """(sent, status) for one HTML-formatted message.

    Never raises: a failed notification must not break the forecast that
    triggered it. The request URL contains the bot token, so network errors
    are reported by type only, never by their text.
    """
    if not bot_token or not chat_id:
        return False, "Bot Token or Chat ID not configured"
    http = session or requests
    try:
        r = http.post(API_URL.format(token=bot_token), timeout=timeout, data={
            "chat_id": chat_id, "text": text, "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        })
    except requests.RequestException as e:
        logger.error("Telegram request failed: %s", type(e).__name__)
        return False, f"Network error ({type(e).__name__})"
    if r.status_code == 200:
        return True, "Message sent!"
    reason = _description(r)
    logger.error("Telegram API error %s: %s", r.status_code, reason)
    return False, f"API Error: {r.status_code} {reason}".strip()
