"""Owner console: the site owner's own page. Rendering and session state only.

Reached at ``?page=owner`` and not linked from the public dashboard. It stays
locked until ``[owner] password`` is set in the Streamlit secrets; Telegram
uses the ``[telegram]`` secrets, so no credential is ever typed into the page.
The logic lives in ``owner``; message text in ``briefing``.
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Sequence

import streamlit as st

import briefing
import market_intel as mi
import owner
import styles
import telegram_client
from timeframes import Timeframe

PAGE_PARAM, PAGE_VALUE = "page", "owner"
RECORD_LIMIT = 300                       # enough for a day of 15m forecasts plus pending ones
FAILED_LOGIN_DELAY_S = 1.5
STATE_VARIANT = {owner.JobState.ON_SCHEDULE: "up", owner.JobState.LATE: "warning",
                 owner.JobState.STOPPED: "down", owner.JobState.NO_DATA: "neutral"}

_AUTH = "owner_ok"
_SENT = "owner_alerted"                  # {(trigger, candle_time)} already sent this session


def _md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def is_requested() -> bool:
    return st.query_params.get(PAGE_PARAM) == PAGE_VALUE


def _authenticated() -> bool:
    return bool(st.session_state.get(_AUTH))


def _trigger_key(trigger: owner.Trigger) -> str:
    return f"owner_trigger_{trigger.name.lower()}"


def _enabled_triggers() -> set[owner.Trigger]:
    return {t for t in owner.Trigger if st.session_state.get(_trigger_key(t))}


# ==============================================================================
# SECTIONS
# ==============================================================================

def _login(secrets: owner.OwnerSecrets) -> None:
    with st.form("owner_login", clear_on_submit=True):
        given = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Unlock")
    if not submitted:
        return
    if owner.password_matches(given, secrets.password):
        st.session_state[_AUTH] = True
        st.rerun()
    time.sleep(FAILED_LOGIN_DELAY_S)      # slows down guessing
    st.error("Wrong password.")


def _job_section(store, lanes: Sequence[Timeframe], now: datetime) -> None:
    _md(styles.section_header("Scheduled job", f"TRACK RECORD · {store.label.upper()}"))
    if store.label != "Supabase":
        _md(styles.callout("<strong>Not connected to Supabase.</strong> Forecasts go to a local file "
                           "that resets on every redeploy. Add the <code>[supabase]</code> secrets.",
                           "warning"))
    rows = []
    for tf in lanes:
        record, err = mi.safe(store.recent, tf.version, RECORD_LIMIT)
        if err:
            rows.append([tf.name, styles.pill("Unreadable", "down"), "—", "—", "—", "—", err])
            continue
        h = owner.lane_health(tf.key, tf.version, record, now, tf.candle)
        rows.append([
            tf.name, styles.pill(h.state.value, STATE_VARIANT[h.state]),
            f"{h.latest_target:%d %b %H:%M}" if h.latest_target else "—",
            f"{h.logged_day}/{h.closes_day} ({h.coverage_day:.0%})",
            f"{h.pending}",
            f"{h.hits_day}/{h.scored_day} ({h.hit_rate_day:.0%})" if h.scored_day else "none",
            tf.version,
        ])
    _md(styles.table(["Timeframe", "Status", "Newest target (UTC)", "Closes logged, 24h", "Not scored yet",
                      "Last 24h right", "Model"], rows, numeric=(3, 4, 5)))
    _md(styles.note(
        "Each run logs the forming candle's close, so the newest target sits in the future while the job "
        "runs. <em>Late</em> means more than 30 minutes behind, <em>Stopped</em> more than two hours. "
        "Closes logged below 100% means runs were missed: the Supabase scheduler starts the job every "
        "15 minutes once its GitHub token is in Vault, and GitHub's own, less punctual schedule backs it up. "
        "GitHub disables that fallback after 60 days without commits; re-enable "
        "<em>forecast (GitHub schedule)</em> in the Actions tab."))


def _telegram_section(secrets: owner.OwnerSecrets, now: datetime) -> None:
    _md(styles.section_header("Telegram", "READY" if secrets.telegram_ready else "NOT CONFIGURED"))
    if not secrets.telegram_ready:
        _md(styles.callout("Add <code>bot_token</code> and <code>chat_id</code> under "
                           "<code>[telegram]</code> in the app's secrets to send messages from here. "
                           "The scheduled job reads its own copies from the GitHub repository secrets."))
        return
    if st.button("Send a test message"):
        sent, detail = telegram_client.send_message(secrets.bot_token, secrets.chat_id,
                                                    briefing.connection_test(now))
        (st.success if sent else st.error)("Sent. Check Telegram." if sent else f"Not sent: {detail}")


def _alerts_section(secrets: owner.OwnerSecrets, reading: owner.IndicatorReading | None,
                    interval: str, app_url: str | None) -> None:
    _md(styles.section_header("Indicator alerts", f"{interval.upper()} CANDLES · THIS TAB ONLY"))
    for trigger in owner.Trigger:
        st.checkbox(trigger.value, key=_trigger_key(trigger))
    if reading is None:
        _md(styles.note("No indicator reading right now, so nothing is checked."))
        return
    sent = send_indicator_alerts(secrets, reading, interval, app_url)
    if sent:
        st.success(f"Sent: {', '.join(sent)}")
    _md(styles.note(
        f"Now: RSI {reading.rsi:.1f} · MACD {reading.macd:,.2f} vs signal {reading.signal:,.2f} "
        f"({reading.candle_time:%H:%M} UTC candle). Checked whenever this page runs, at most once per "
        "trigger per candle; turn on <em>Auto-refresh</em> in the sidebar to keep checking every minute. "
        "Forecast alerts and the daily brief come from the scheduled job, not from here."))


# ==============================================================================
# PAGE
# ==============================================================================

def send_indicator_alerts(secrets: owner.OwnerSecrets, reading: owner.IndicatorReading,
                          interval: str, app_url: str | None) -> list[str]:
    """Telegram each enabled trigger that fired, once per trigger per candle. Owner sessions only."""
    if not (_authenticated() and secrets.telegram_ready):
        return []
    already = st.session_state.setdefault(_SENT, set())
    sent = []
    for trigger in owner.fired(reading, _enabled_triggers()):
        key = (trigger, reading.candle_time)
        if key in already:
            continue
        ok, _ = telegram_client.send_message(
            secrets.bot_token, secrets.chat_id,
            briefing.indicator_alert(trigger.value, reading, interval, app_url))
        if ok:
            already.add(key)
            sent.append(trigger.value)
    return sent


def render(secrets: owner.OwnerSecrets, store, lanes: Sequence[Timeframe],
           reading: owner.IndicatorReading | None, interval: str, now: datetime,
           app_url: str | None = None) -> None:
    _md(styles.page_header(
        eyebrow_text="Owner · not public",
        title="Owner console.",
        subtitle="Is the scheduled job keeping up, can the bot reach Telegram, and which indicator "
                 "alerts this tab sends.",
        meta_html=f'<div>{now:%H:%M} UTC</div><div><a href="./" target="_self">Back to the dashboard</a></div>',
    ))
    if secrets.locked:
        _md(styles.empty_state("Locked", "Set <code>password</code> under <code>[owner]</code> in the "
                                         "app's secrets to open this page."))
        return
    if not _authenticated():
        _login(secrets)
        return
    _job_section(store, lanes, now)
    _telegram_section(secrets, now)
    _alerts_section(secrets, reading, interval, app_url)
    if st.button("Lock"):
        st.session_state[_AUTH] = False
        st.rerun()
