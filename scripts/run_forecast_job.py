"""Run the scheduled forecast job once. GitHub Actions calls this every 15 minutes.

    python scripts/run_forecast_job.py             # every timeframe: log, score, alert
    python scripts/run_forecast_job.py --brief     # ... and send the daily Telegram brief
    python scripts/run_forecast_job.py --dry-run   # local JSON store; print messages, send nothing

Environment (GitHub Actions secrets):
    SUPABASE_URL, SUPABASE_KEY            required, except with --dry-run
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  optional; without them nothing is sent

Exits 1 when any timeframe couldn't be forecast or logged, so the failed run
shows in GitHub; the other timeframes are still logged. Notification problems
are reported as warnings and don't fail the run.
"""
import argparse
import logging
import os
import sys
from datetime import datetime, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
import forecast_job  # noqa: E402
import forecaster as fc  # noqa: E402
import macro  # noqa: E402
import telegram_client  # noqa: E402
import timeframes  # noqa: E402
import track_record as tr  # noqa: E402


def http_session() -> requests.Session:
    """Retries reads on flaky networks. Writes (inserts, Telegram) are never retried."""
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset({"GET"}))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def make_store(dry_run: bool, session: requests.Session) -> tr.PredictionStore:
    if dry_run:
        return tr.JsonFileStore(os.path.join(ROOT, config.TRACK_RECORD_FALLBACK_PATH))
    url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_KEY", "")
    if not (url and key):
        raise SystemExit("SUPABASE_URL and SUPABASE_KEY must be set (or pass --dry-run).")
    return tr.SupabaseStore(url, key, session=session)


def make_notifier(dry_run: bool, session: requests.Session) -> forecast_job.Notifier | None:
    if dry_run:
        def show(text: str) -> tuple[bool, str]:
            print(f"--- message ---\n{text}\n---------------")
            return True, "printed"
        return show
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if not (token and chat):
        return None
    return lambda text: telegram_client.send_message(token, chat, text, session=session)


def make_lanes(session: requests.Session) -> list[forecast_job.Lane]:
    """One lane per timeframe, shortest candle first."""
    def klines(interval: str):
        return lambda: fc.recent_klines(config.BINANCE_BASE_URL, config.BINANCE_SYMBOL,
                                        config.BINANCE_LIMIT, interval=interval, session=session)

    return [forecast_job.Lane(tf.key, fc.Forecaster.load(os.path.join(ROOT, tf.artifact)),
                              tf.version, klines(tf.key))
            for tf in sorted(timeframes.TIMEFRAMES, key=lambda t: t.minutes)]


def make_sources(session: requests.Session) -> forecast_job.Sources:
    return forecast_job.Sources(
        closes=lambda targets: tr.binance_closes(targets, config.BINANCE_BASE_URL,
                                                 config.BINANCE_SYMBOL, session=session),
        calendar=macro.fetch_calendar,
        fomc=macro.fetch_fomc_calendar,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brief", action="store_true", help="also send the daily brief")
    ap.add_argument("--dry-run", action="store_true", help="local store, print instead of sending")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    session = http_session()
    store = make_store(args.dry_run, session)
    try:
        report = forecast_job.run(
            make_lanes(session), store, make_sources(session), make_notifier(args.dry_run, session),
            datetime.now(timezone.utc), brief=args.brief, window=config.TRACK_RECORD_WINDOW,
            app_url=config.APP_URL)
    except Exception as e:
        print(f"::error::Forecast job failed: {type(e).__name__}: {e}")
        return 1
    print(report.summary())
    for problem in report.problems:
        print(f"::warning::{problem}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
