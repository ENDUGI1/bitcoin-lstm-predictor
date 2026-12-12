"""Macro context for Bitcoin: Fed policy, the economic calendar and headlines.

Data and maths only, no Streamlit. Every source is public and needs no key:

* Fed funds target range and EFFR: the New York Fed's Markets API, with FRED
  graph CSVs (St. Louis Fed) as the fallback
* FOMC meeting schedule, 2021 onwards: federalreserve.gov
* Market-implied odds for the next decision: 30-day Fed funds futures (CME,
  via Yahoo Finance), read with the CME FedWatch method
* This week's economic calendar: ForexFactory's weekly JSON feed
* Headlines: RSS from the Federal Reserve and crypto outlets
"""
from __future__ import annotations

import calendar as _calendar
import html
import logging
import math
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from io import StringIO
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

HTTP_TIMEOUT = 10
FRED_TIMEOUT = 30                   # FRED's CSV endpoint routinely takes ~10 s per series
FEED_TIMEOUT = 5                    # one slow outlet must not hold up the rest
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; btc-dashboard/1.0)"}
MAX_FEED_BYTES = 2_000_000

NYFED_EFFR_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
RATE_HISTORY_START = "2021-01-01"   # far enough back to size every decision in the FOMC history
FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FED_PRESS_FEED = ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml")
NEWS_FEEDS = (
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("The Block", "https://www.theblock.co/rss.xml"),
    ("Bitcoin Magazine", "https://bitcoinmagazine.com/feed"),
)

US_EASTERN = "America/New_York"
FOMC_DECISION_HOUR_ET = 14          # statements are released at 2:00 p.m. ET
RATE_STEP_BP = 25
FUTURES_MONTH_CODES = "FGHJKMNQUVXZ"


def _get(url: str, params=None, timeout: int = HTTP_TIMEOUT) -> requests.Response:
    r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r


def _get_capped(url: str, limit: int = MAX_FEED_BYTES) -> bytes:
    """Body of a third-party feed, refusing anything implausibly large."""
    with requests.get(url, headers=HEADERS, timeout=FEED_TIMEOUT, stream=True) as r:
        r.raise_for_status()
        body = r.raw.read(limit + 1, decode_content=True)
    if len(body) > limit:
        raise ValueError(f"feed larger than {limit:,} bytes")
    return body


class CachedSource:
    """A slow or rate-limited source, served from memory.

    Refetches only once the value is older than ``fresh_for``. After a failure
    it waits ``backoff`` before trying again and keeps serving the last good
    value meanwhile, so a 429 never turns into a retry on every page load.
    Fetches are serialized, so concurrent sessions can't burst the source.
    """

    def __init__(self, fetch: Callable[[], object], fresh_for: timedelta, backoff: timedelta,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self._fetch, self._fresh_for, self._backoff, self._clock = fetch, fresh_for, backoff, clock
        self._lock = threading.Lock()
        self._value = self._fetched = self._error = self._retry_at = None
        self._has_value = False

    def get(self):
        with self._lock:
            now = self._clock()
            if self._has_value and now - self._fetched < self._fresh_for:
                return self._value
            if self._retry_at is not None and now < self._retry_at:
                if self._has_value:
                    return self._value
                raise self._error
            try:
                value = self._fetch()
            except Exception as e:  # noqa: BLE001 — remembered, then re-raised or covered by the last value
                self._error, self._retry_at = e, now + self._backoff
                if self._has_value:
                    logger.warning("Serving stale data after a failed refresh: %s", e)
                    return self._value
                raise
            self._value, self._fetched, self._has_value = value, now, True
            self._error = self._retry_at = None
            return value


def _eastern_to_utc(year: int, month: int, day: int, hour: int) -> datetime:
    return (pd.Timestamp(year=year, month=month, day=day, hour=hour)
            .tz_localize(US_EASTERN).tz_convert("UTC").to_pydatetime())


# ==============================================================================
# FED POLICY
# ==============================================================================

@dataclass(frozen=True)
class FomcMeeting:
    decision_time: datetime          # UTC; 2:00 p.m. ET on the meeting's last day
    has_projections: bool            # meetings marked * publish the Summary of Economic Projections

    @property
    def month(self) -> pd.Period:
        return pd.Period(self.decision_time.astimezone(timezone.utc).date(), freq="M")


_MONTHS = {m.lower(): i for i, m in enumerate(_calendar.month_abbr) if m}
_PANEL = re.compile(r"(\d{4}) FOMC Meetings")
_ROW_MONTH = re.compile(r'fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>')
_ROW_DATE = re.compile(r'fomc-meeting__date[^>]*>([^<]+)<')
_DAYS = re.compile(r"^(\d{1,2})(?:\s*-\s*(\d{1,2}))?(\*)?")


def _parse_meeting(year: int, month_text: str, date_text: str) -> FomcMeeting | None:
    date_text = html.unescape(date_text).strip()
    if "notation" in date_text.lower() or "unscheduled" in date_text.lower():
        return None                  # not a scheduled 2 p.m. decision
    m = _DAYS.match(date_text)
    if not m:
        return None
    months = [_MONTHS[p.strip()[:3].lower()] for p in month_text.split("/")]
    first_day, last_day = int(m.group(1)), int(m.group(2) or m.group(1))
    end_month = months[-1] if last_day < first_day else months[0]   # "Jan/Feb 31-1" ends in Feb
    return FomcMeeting(_eastern_to_utc(year, end_month, last_day, FOMC_DECISION_HOUR_ET),
                       has_projections=bool(m.group(3)))


def parse_fomc_calendar(page: str) -> list[FomcMeeting]:
    """Scheduled FOMC decisions from the Fed's calendar page, oldest first."""
    heads = list(_PANEL.finditer(page))
    meetings = []
    for i, head in enumerate(heads):
        panel = page[head.end(): heads[i + 1].start() if i + 1 < len(heads) else len(page)]
        for month_text, date_text in zip(_ROW_MONTH.findall(panel), _ROW_DATE.findall(panel)):
            meeting = _parse_meeting(int(head.group(1)), month_text, date_text)
            if meeting:
                meetings.append(meeting)
    if not meetings:
        raise ValueError("no FOMC meetings found on the calendar page")
    return sorted(set(meetings), key=lambda m: m.decision_time)


def fetch_fomc_calendar() -> list[FomcMeeting]:
    return parse_fomc_calendar(_get(FOMC_CALENDAR_URL).text)


def next_meeting(meetings: Sequence[FomcMeeting], now: datetime) -> FomcMeeting | None:
    return next((m for m in meetings if m.decision_time > now), None)


def parse_fred_csv(text: str) -> pd.Series:
    """One FRED series as a float Series on a UTC date index. Missing values dropped."""
    df = pd.read_csv(StringIO(text))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0], utc=True)
    return s.dropna()


def fetch_fred_series(series_id: str) -> pd.Series:
    s = parse_fred_csv(_get(FRED_CSV_URL, params={"id": series_id}, timeout=FRED_TIMEOUT).text)
    if s.empty:
        raise ValueError(f"FRED {series_id}: empty series")
    return s


@dataclass(frozen=True)
class PolicyRate:
    lower: float
    upper: float
    effr: float
    as_of: datetime                  # last date the source has published
    upper_history: pd.Series         # target upper bound by date, for decision sizes
    source: str                      # "NY Fed" or "FRED", shown next to the numbers


_NYFED_COLUMNS = {"effectiveDate", "percentRate", "targetRateFrom", "targetRateTo"}


def parse_nyfed_rates(payload: Mapping) -> PolicyRate:
    """The NY Fed's daily EFFR records, each of which carries the target range that day."""
    df = pd.DataFrame(payload.get("refRates") or [])
    if df.empty or not _NYFED_COLUMNS <= set(df.columns):
        raise ValueError("NY Fed: no EFFR records")
    df.index = pd.to_datetime(df["effectiveDate"], utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()     # the API lists newest first
    last = df.iloc[-1]
    return PolicyRate(lower=float(last["targetRateFrom"]), upper=float(last["targetRateTo"]),
                      effr=float(last["percentRate"]), as_of=df.index[-1].to_pydatetime(),
                      upper_history=pd.to_numeric(df["targetRateTo"], errors="coerce").dropna(),
                      source="NY Fed")


def fetch_policy_rate_nyfed(now: datetime) -> PolicyRate:
    """One request for the range, EFFR and their history: about 2 s, against ~10 s per FRED series."""
    params = {"startDate": RATE_HISTORY_START, "endDate": now.date().isoformat()}
    return parse_nyfed_rates(_get(NYFED_EFFR_URL, params=params).json())


def fetch_policy_rate_fred() -> PolicyRate:
    with ThreadPoolExecutor(max_workers=3) as ex:
        lower, upper, effr = ex.map(fetch_fred_series, ("DFEDTARL", "DFEDTARU", "EFFR"))
    return PolicyRate(lower=float(lower.iloc[-1]), upper=float(upper.iloc[-1]),
                      effr=float(effr.iloc[-1]), as_of=upper.index[-1].to_pydatetime(),
                      upper_history=upper, source="FRED")


def fetch_policy_rate(now: datetime | None = None) -> PolicyRate:
    """From the NY Fed, or from FRED when the NY Fed is unreachable."""
    try:
        return fetch_policy_rate_nyfed(now or datetime.now(timezone.utc))
    except Exception as e:
        logger.info(f"NY Fed rates failed ({e}); trying FRED")
        return fetch_policy_rate_fred()


def decision_bp(upper_history: pd.Series, meeting: FomcMeeting) -> int | None:
    """Size of a decision in bp, from the target's upper bound either side of it.

    The new range takes effect the day after the statement, so the rate data
    shows it one day later. None while that day isn't published yet.
    """
    day = pd.Timestamp(meeting.decision_time.astimezone(timezone.utc).date(), tz="UTC")
    before = upper_history.loc[:day]
    after = upper_history.loc[day + timedelta(days=1):]
    if before.empty or after.empty:
        return None
    return int(round((after.iloc[0] - before.iloc[-1]) * 100))


# ---------- market-implied odds (CME FedWatch method) ----------

def futures_ticker(month: pd.Period) -> str:
    """Yahoo symbol of the 30-day Fed funds future settling on ``month``."""
    return f"ZQ{FUTURES_MONTH_CODES[month.month - 1]}{month.year % 100:02d}.CBT"


def fetch_implied_rates(months: Iterable[pd.Period]) -> pd.Series:
    """Futures-implied average EFFR (%) per contract month: 100 − price."""
    import yfinance as yf                    # heavy import, only needed here

    months = list(months)
    tickers = {futures_ticker(m): m for m in months}
    data = yf.download(list(tickers), period="5d", interval="1d", progress=False,
                       auto_adjust=False, threads=True)
    closes = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    last = closes.ffill().iloc[-1].dropna()
    implied = pd.Series({tickers[t]: 100.0 - float(p) for t, p in last.items() if t in tickers})
    if implied.empty:
        raise ValueError("no Fed funds futures prices returned")
    return implied.sort_index()


@dataclass(frozen=True)
class MeetingOdds:
    meeting: FomcMeeting
    start_rate: float                # rate the market expects going into the meeting
    end_rate: float                  # rate it expects coming out of it

    @property
    def expected_bp(self) -> float:
        return (self.end_rate - self.start_rate) * 100

    @property
    def outcomes(self) -> list[tuple[int, float]]:
        """(change in bp, probability), most likely first. Moves are in 25 bp steps."""
        steps = abs(self.expected_bp) / RATE_STEP_BP
        k, frac = int(math.floor(steps)), steps - math.floor(steps)
        sign = 1 if self.expected_bp >= 0 else -1
        pairs = [(sign * k * RATE_STEP_BP, 1 - frac), (sign * (k + 1) * RATE_STEP_BP, frac)]
        return sorted([(bp, p) for bp, p in pairs if p >= 0.005], key=lambda x: -x[1])


def meeting_odds(meeting: FomcMeeting, implied: Mapping[pd.Period, float],
                 meeting_months: set[pd.Period], effr: float, now: datetime) -> MeetingOdds:
    """Expected rate before and after one meeting, from the futures strip.

    A meeting-free month's contract prices a single rate for the whole month, so
    it is used directly: the month after the meeting gives the post-meeting
    rate, the month before gives the pre-meeting rate. Whatever is still
    missing is solved from the meeting month's contract, whose price averages
    the old rate over the days up to the decision and the new rate after it.
    """
    m = meeting.month
    if m not in implied:
        raise KeyError(f"no futures price for {m}")
    days = m.days_in_month
    d = meeting.decision_time.astimezone(timezone.utc).day      # days at the old rate
    avg = implied[m]

    start = end = None
    if m == pd.Period(now.astimezone(timezone.utc).date(), freq="M"):
        start = effr                 # no decision has happened yet this month
    elif (m - 1) not in meeting_months and (m - 1) in implied:
        start = implied[m - 1]
    if (m + 1) not in meeting_months and (m + 1) in implied:
        end = implied[m + 1]
    if start is None and end is None:
        start = effr
    if end is None:
        end = (days * avg - d * start) / (days - d)
    if start is None:
        start = (days * avg - (days - d) * end) / d
    return MeetingOdds(meeting, start_rate=float(start), end_rate=float(end))


def outcome_label(bp: int) -> str:
    if bp == 0:
        return "Hold"
    return f"{'Hike' if bp > 0 else 'Cut'} {abs(bp)}bp"


# ==============================================================================
# ECONOMIC CALENDAR
# ==============================================================================

@dataclass(frozen=True)
class EconEvent:
    time: datetime                   # UTC
    title: str
    country: str
    impact: str                      # High | Medium | Low | Holiday
    forecast: str
    previous: str


def parse_ff_calendar(rows: Iterable[Mapping]) -> list[EconEvent]:
    events = []
    for r in rows:
        try:
            when = pd.Timestamp(r["date"]).tz_convert("UTC").to_pydatetime()
        except (KeyError, ValueError, TypeError):
            continue
        events.append(EconEvent(when, html.unescape(str(r.get("title", ""))).strip(),
                                str(r.get("country", "")), str(r.get("impact", "")),
                                str(r.get("forecast") or ""), str(r.get("previous") or "")))
    return sorted(events, key=lambda e: e.time)


def fetch_calendar() -> list[EconEvent]:
    events = parse_ff_calendar(_get(FF_CALENDAR_URL).json())
    if not events:
        raise ValueError("empty economic calendar")
    return events


def us_events(events: Iterable[EconEvent], impacts=("High", "Medium")) -> list[EconEvent]:
    return [e for e in events if e.country == "USD" and e.impact in impacts]


def events_near(events: Iterable[EconEvent], now: datetime,
                before: timedelta = timedelta(minutes=30),
                after: timedelta = timedelta(hours=1)) -> list[EconEvent]:
    """High-impact US releases from ``before`` ago to ``after`` ahead of now."""
    return [e for e in us_events(events, ("High",)) if now - before <= e.time <= now + after]


# ==============================================================================
# BTC AROUND FOMC DECISIONS
# ==============================================================================

BINANCE_KLINE_LIMIT = 1000


def _klines(base_url: str, symbol: str, interval: str, start: datetime, limit: int) -> pd.DataFrame:
    rows = _get(f"{base_url}/api/v3/klines", params={
        "symbol": symbol, "interval": interval, "limit": limit,
        "startTime": int(start.timestamp() * 1000)}).json()
    df = pd.DataFrame([(int(k[0]), float(k[1]), float(k[4])) for k in rows],
                      columns=["open_time", "Open", "Close"])
    df.index = pd.to_datetime(df.pop("open_time"), unit="ms", utc=True)
    return df


def fetch_btc_hourly(start: datetime, base_url: str, symbol: str = "BTCUSDT",
                     hours: int = 25) -> pd.DataFrame:
    """Hourly BTC candles (Open, Close) from the hour at ``start``."""
    return _klines(base_url, symbol, "1h", start, hours)


def fetch_btc_daily_closes(since: datetime, base_url: str, symbol: str = "BTCUSDT") -> pd.Series:
    """Daily BTC closes from ``since`` to today, paging through Binance's 1,000-row limit."""
    frames, cursor = [], since
    while True:
        page = _klines(base_url, symbol, "1d", cursor, BINANCE_KLINE_LIMIT)
        if page.empty:
            break
        frames.append(page)
        if len(page) < BINANCE_KLINE_LIMIT:
            break
        cursor = (page.index[-1] + timedelta(days=1)).to_pydatetime()
    if not frames:
        raise ValueError("no daily BTC candles returned")
    return pd.concat(frames)["Close"]


def move_after(hourly: pd.DataFrame, start: datetime, hours: int = 24) -> float | None:
    """Return from the open of the hour at ``start`` to the close ``hours`` later."""
    start_ts = pd.Timestamp(start).tz_convert("UTC")
    window = hourly.loc[start_ts: start_ts + timedelta(hours=hours - 1)]
    if len(window) < hours or window.index[0] != start_ts:
        return None
    return float(window["Close"].iloc[-1] / window["Open"].iloc[0] - 1)


@dataclass(frozen=True)
class Reaction:
    meeting: FomcMeeting
    decision_bp: int | None
    move: float                      # BTC return over the 24h after the statement


@dataclass(frozen=True)
class ReactionSummary:
    n: int
    median_abs: float                # median |24h move| after a decision
    typical_abs: float               # median |24h move| on any day
    ups: int
    by_decision: dict                # "Cut" / "Hold" / "Hike" -> (n, median signed move)

    @property
    def ratio(self) -> float:
        return self.median_abs / self.typical_abs if self.typical_abs else float("nan")


def summarize_reactions(reactions: Sequence[Reaction], typical_abs: float) -> ReactionSummary | None:
    if not reactions:
        return None
    moves = np.array([r.move for r in reactions])
    groups: dict[str, list[float]] = {}
    for r in reactions:
        if r.decision_bp is not None:
            key = "Hold" if r.decision_bp == 0 else ("Hike" if r.decision_bp > 0 else "Cut")
            groups.setdefault(key, []).append(r.move)
    return ReactionSummary(
        n=len(reactions), median_abs=float(np.median(np.abs(moves))), typical_abs=float(typical_abs),
        ups=int((moves > 0).sum()),
        by_decision={k: (len(v), float(np.median(v))) for k, v in groups.items()},
    )


def typical_daily_move(daily_close: pd.Series) -> float:
    """Median absolute close-to-close daily return."""
    return float(daily_close.pct_change().abs().dropna().median())


def fomc_reactions(meetings: Sequence[FomcMeeting], upper_history: pd.Series | None,
                   hourly_from: Callable[[datetime], pd.DataFrame], now: datetime,
                   hours: int = 24, workers: int = 8) -> list[Reaction]:
    """BTC's move after each past decision whose full window has closed.

    A meeting whose candles can't be fetched is skipped; if none can be, raises.
    """
    done = [m for m in meetings if m.decision_time + timedelta(hours=hours) <= now]

    def one(m: FomcMeeting) -> Reaction | None:
        try:
            move = move_after(hourly_from(m.decision_time), m.decision_time, hours)
        except (requests.RequestException, ValueError) as e:
            logger.warning("No BTC candles after the %s decision: %s", m.decision_time.date(), e)
            return None
        if move is None:
            return None
        size = decision_bp(upper_history, m) if upper_history is not None else None
        return Reaction(m, size, move)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        found = [r for r in ex.map(one, done) if r is not None]
    if done and not found:
        raise ConnectionError("no BTC candles around past FOMC decisions")
    return found


# ==============================================================================
# HEADLINES
# ==============================================================================

@dataclass(frozen=True)
class Headline:
    published: datetime              # UTC
    title: str                       # plain text; escape before rendering
    link: str                        # http(s) only
    source: str
    tags: tuple[str, ...]


TAG_PATTERNS = (
    ("Fed", re.compile(r"\b(fed|fomc|powell|rate cuts?|rate hikes?|interest rates?|central bank)\b", re.I)),
    # "Treasury", "yield" and "dollar" alone also mean crypto treasury firms, staking yields and
    # "billion-dollar"; only their macro senses count.
    ("Macro", re.compile(r"\b(inflation|cpi|pce|jobs report|payrolls?|unemployment|recession|gdp"
                         r"|tariffs?|treasuries|u\.?s\.? treasury|treasury (yields?|secretary|bonds?)"
                         r"|bond yields?|dollar index|dxy|greenback)\b", re.I)),
    ("ETF", re.compile(r"\b(etfs?|ibit|blackrock|fidelity|grayscale)\b", re.I)),
    ("Regulation", re.compile(r"\b(sec|cftc|regulat\w*|senate|congress|lawmakers?|bill)\b", re.I)),
    ("Bitcoin", re.compile(r"\b(bitcoin|btc)\b", re.I)),
)


def tag_headline(title: str) -> tuple[str, ...]:
    return tuple(tag for tag, pattern in TAG_PATTERNS if pattern.search(title))


def _safe_link(url: str) -> str | None:
    url = (url or "").strip()
    return url if re.match(r"^https?://[^\s\"'<>]+$", url) else None


def parse_rss(body: bytes, source: str, always_tag: str | None = None) -> list[Headline]:
    root = ET.fromstring(body)
    out = []
    for item in root.iter("item"):
        title = html.unescape(re.sub(r"<[^>]+>", "", item.findtext("title") or "")).strip()
        link = _safe_link(item.findtext("link") or "")
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if not title or not link:
            continue
        tags = tag_headline(title)
        if always_tag and always_tag not in tags:
            tags = (always_tag,) + tags
        out.append(Headline(published, title, link, source, tags))
    return out


def _normalized(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def merge_headlines(batches: Iterable[Sequence[Headline]], now: datetime,
                    max_age: timedelta, limit: int) -> list[Headline]:
    """Relevant (tagged), recent, de-duplicated headlines, newest first."""
    seen, out = set(), []
    pool = sorted((h for batch in batches for h in batch), key=lambda h: h.published, reverse=True)
    for h in pool:
        key = _normalized(h.title)
        if not h.tags or key in seen or not (now - max_age <= h.published <= now + timedelta(minutes=5)):
            continue
        seen.add(key)
        out.append(h)
    return out[:limit]


def fetch_headlines(now: datetime, max_age: timedelta = timedelta(hours=48),
                    limit: int = 14) -> tuple[list[Headline], list[str]]:
    """Merged headlines plus the names of feeds that failed."""
    feeds = [(FED_PRESS_FEED, "Fed")] + [(f, None) for f in NEWS_FEEDS]

    def one(spec):
        (source, url), tag = spec
        return parse_rss(_get_capped(url), source, tag)

    batches, failed = [], []
    with ThreadPoolExecutor(max_workers=len(feeds)) as ex:
        futures = {spec[0][0]: ex.submit(one, spec) for spec in feeds}
        for source, fut in futures.items():
            try:
                batches.append(fut.result())
            except Exception as e:  # noqa: BLE001 — one dead feed must not sink the rest
                logger.warning("Feed %s failed: %s", source, e)
                failed.append(source)
    if not batches:
        raise ConnectionError("no news feed reachable")
    return merge_headlines(batches, now, max_age, limit), failed
