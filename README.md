# Bitcoin Forecaster

A probabilistic forecaster for Bitcoin's next close on 15-minute, 1-hour and
4-hour candles. Gradient-boosted trees read price, volatility and Binance order
flow. Instead of one price, they give the chance the close finishes higher and
the range it will likely land in. Every forecast goes into a public track
record that can't be edited, one per timeframe. Around it
sits the market context a trader checks every day (sentiment, on-chain
valuation, derivatives positioning, liquidity, macro and risk tools) and an
Investor view for spot holders: a DCA simulator, halving cycles side by side,
what a day, week or month usually does, and how long holding has taken to pay off. Shipped as a Streamlit dashboard
with live data.

**[Live demo](https://btc-predict-lstm-057.streamlit.app/)**
&nbsp;·&nbsp;
**[Training script](./scripts/train_forecaster.py)**
&nbsp;·&nbsp;
**[Model cards](./models/)** (live versions in [`registry.json`](./models/registry.json))

[![The Forecast view: live BTC price, RSI and MACD on 15-minute candles](./docs/hero.png)](https://btc-predict-lstm-057.streamlit.app/)

---

## Overview

Most ML crypto-prediction projects ship as Jupyter notebooks. This one is a
running product: a single-page dashboard that pulls real-time BTC candles, runs
them through the forecaster, and shows the forecast next to the model's own
live accuracy, measured against honest baselines.

The interface is built around a restrained, editorial design system called
**Quiet Quant** (see `styles.py`). The goal is to look like a serious trading
tool — not a generic AI demo.

## The model

| | |
|---|---|
| **Model** | scikit-learn `HistGradientBoosting`: one classifier for the direction, three quantile regressors for the 10th, 50th and 90th percentile of the return |
| **Inputs** | 28 features from finished candles: returns over 1 to 96 candles, volatility, candle range and body, RSI, MACD, distance from EMA 21/55/200, time of day, and Binance order flow (taker buy share, trade counts) |
| **Output** | P(next close > last close), an 80% range, and a median |
| **Timeframes** | One model per candle size, same recipe ([`timeframes.py`](./timeframes.py)): 15m trained on candles since June 2024 (~89,000), 1h since 2020 (~61,000), 4h since 2018 (~19,600) |
| **Evaluation** | Walk-forward: each test window (30, 90 and 180 days for 15m, 1h and 4h) is predicted by a model trained only on data before it |

`build_features` is shared by training and the app, so the two can't drift
apart. A test checks that the 1,000 candles the app fetches reproduce the
training features.

### Out-of-sample results

Three test windows per timeframe. "Base rate" is what always calling the side
that happened more often would have scored on the same closes.

| | 15m | 1h | 4h |
|---|---|---|---|
| Test period | Sep – Dec 2026 | Mar – Dec 2026 | Jun 2025 – Dec 2026 |
| Forecasts | 8,631 | 6,479 | 3,240 |
| Direction hit rate | **52.2%** | **53.0%** | **52.0%** |
| Base rate | 51.5% | 50.8% | 50.3% |
| Windows beating the base rate | 2 of 3 | 2 of 3 | 3 of 3 |
| High-conviction calls (top 20%) | **53.2%** (50.9–55.6%) | **53.3%** (50.6–56.0%) | **54.2%** (50.3–58.0%) |
| Base rate for those calls | 51.3% | 50.7% | 50.1% |
| 80% range coverage | **80.1%** | **80.4%** | **79.3%** |
| Median vs "no change" | +0.1% less error | +0.2% | +0.1% |

The ranges are well calibrated on every timeframe. The directional edge is
small. On 1h and 4h the 95% interval for high-conviction calls only just clears
the base rate; on 15m it doesn't. The 1h model was strong in its first two
windows and below the base rate in the newest one. Treat these as possible
edges, not proven ones, and smaller than typical trading costs. A short-horizon
close is close to a random walk, and a model that claims 60%+ on it usually has
the future leaking into its features. Settings were chosen on the two older
windows of each timeframe; the newest window was only a final check.

**Calibration.** Grouping the test calls into tenths by the stated chance of a
higher close and checking how often each tenth really closed higher gives an
average gap of 2.0 points on 15m, 2.3 on 1h and 2.9 on 4h. Part of that is
sampling noise: a perfectly calibrated model would still show about 1.4, 1.6
and 2.2 points with this many calls. What is left sits at the extremes. At its
most confident the 1h model said 58.7% and 51.9% happened, outside that tenth's
95% interval, so its strongest calls are overconfident and are better read as
closer to even. On 4h both extremes stay inside their intervals. The Forecast
view draws this as a reliability chart under each model card.

**Recalibration, tested rather than assumed.** Every training run fits an
isotonic map of the stated chance on the earlier test windows and applies it to
the later ones, which it never saw. The map is kept only if it lowers both the
log loss and the calibration gap there. On the current models it does neither
on 15m and 1h (1h's gap goes from 2.8 to 3.6 points) and only the log loss, by
0.0004, on 4h, so all three keep their own chances. The test runs again at
every monthly retrain, and the model card shows its result.

### Why not an LSTM

The dashboard started as a stacked LSTM (60 candles of Close, RSI and MACD in,
one price out). On the same 90 days of candles it lost badly to the simplest
possible baseline:

| | Error per forecast | vs "no change" | Direction hit rate |
|---|---|---|---|
| No change: the price stays where it is | $116 | — | — |
| LSTM v1 | $390 | 236% more error | 50.7% (49.6–51.7%) |
| This forecaster, median | $116 | 0.1% less error | 52.2% (51.1–53.2%) |

The LSTM's scaler was fitted on prices from $3,900 to $73,600, so small errors
in scaled space became hundreds of dollars. Its forecasts moved $324 on
average while the price moved $73, and the predicted move had no correlation
with the real one (−0.004). Predicting a single price is the wrong target for
this horizon. A calibrated probability and range are both more honest and more
useful.

### Why no daily or longer forecast

Daily, weekly and monthly models were built and tested the same way as the
live ones: trained only on the past, scored on the three most recent years,
against always calling the more common direction (51.8% of days closed higher
in those years). None beat it.

| Data | History | Daily hit rate (3 settings) |
|---|---|---|
| Binance, all features | Aug 2017 | 51.2–51.9% |
| Binance, price and volume only | Aug 2017 | 50.1–52.0% |
| Coinbase | Jul 2015 | 49.5–51.5% |
| Bitfinex | Mar 2013 | 50.5–51.5% |
| Yahoo Finance | Sep 2014 | 48.4–50.4% |
| Bitstamp | Aug 2011 | 50.3–51.1% |
| Binance + Fear & Greed | Aug 2017 | 50.9–52.5% |
| Binance + on-chain (MVRV, active addresses, hash rate) | Aug 2017 | 49.9–52.1% |
| Binance + futures funding rate | Aug 2017 | 50.3–54.4% |

Every one of them also had a negative Brier skill: its stated chances were
worse than the base rate's. Longer history did not help, because every exchange
quotes the same price and the older years come from a much smaller market. The
best row, funding rate at 54.4%, was the best of 15 tries; on the three years
before, which played no part in picking it, the same setting hit 50.7% against a
base rate of 52.3%. Weekly data gives about 500 training rows and 52 test weeks a
year, and it lost to the base rate (47–49% vs 54.5%). There are not enough
monthly candles to train on at all, and proving a monthly edge would take
centuries of closes.

So the forecasts stop at 4-hour candles. The chart still shows daily, weekly
and monthly candles for context, and the Investor view shows how often each of
those periods has closed higher since 2014, as history rather than prediction.

## Live pipeline

```
Binance klines (data-api.binance.vision), last 1,000 candles
OHLCV + trade count + taker buy volume
        │  drop the candle still forming
        ▼
build_features  (28 features, the same code as training)
        │
        ├─►  classifier         ─►  P(close > last close)
        └─►  quantile models    ─►  10th / 50th / 90th percentile
        │
        ▼
forecast  ─►  logged to Supabase  ─►  scored after the close  ─►  Telegram
```

A forecast uses finished candles only, so it is the same for every visitor
during a candle. It is logged against the close it targets (the candle forming
at the time) and scored against Binance's real close once that candle finishes.
Forecasts live in Supabase Postgres, so the track record survives restarts and
redeploys. If Binance is unreachable, prices fall back to Yahoo Finance and the
forecast pauses, because Yahoo has no order-flow data.

### Always on

Streamlit Cloud puts idle apps to sleep, so the dashboard alone would only log
forecasts while someone has it open. A GitHub Actions workflow
([`forecast.yml`](.github/workflows/forecast.yml)) runs
[`scripts/run_forecast_job.py`](scripts/run_forecast_job.py) every 15 minutes
instead. Each run:

1. logs the forecast for the forming candle on each timeframe (15m, 1h, 4h),
2. scores every forecast whose close has passed,
3. sends a Telegram alert for a high-conviction call, and
4. once a day (00:03 UTC) sends a brief: price, the next forecast per
   timeframe, the last 24 hours of each track record, high-impact US releases
   and the next FOMC decision.

Every step is safe to repeat. Only the first forecast per candle is stored,
and only the run that stored it sends the alert, so overlapping or late runs
never double up.

GitHub's own schedule turned out to be too unreliable to rely on: in December
2026 the "every 15 minutes" schedule started about six runs a day, and the
morning brief arrived around noon. So the database starts the job instead.
`pg_cron` in Supabase
([migration](supabase/migrations/20261224060000_dispatch_forecast_job.sql))
calls GitHub's `workflow_dispatch` API at :00, :15, :30 and :45, and once more
at 00:03 UTC with the brief. GitHub's schedule
([`forecast-schedule.yml`](.github/workflows/forecast-schedule.yml)) stays on
as a fallback without the brief, so the brief never arrives twice. Missed runs
leave gaps, and since the gaps depend on the scheduler rather than on the
market, they can't flatter the record. The dashboard logs forecasts too, so
they all cover for each other.

Setup: add these repository secrets under *Settings → Secrets and variables →
Actions*, then start the workflow once from the *Actions* tab.

| Secret | Value |
|---|---|
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_KEY` | Supabase **publishable** key |
| `TELEGRAM_BOT_TOKEN` | optional: token from @BotFather |
| `TELEGRAM_CHAT_ID` | optional: the chat that receives alerts and the brief |

To let Supabase start the job on time:

1. Apply the migration (it does nothing until step 3).
2. On GitHub, create a fine-grained personal access token for this repository
   only, with the single permission **Actions: Read and write**.
3. In the Supabase dashboard, open *Vault* (under *Integrations*), add a new
   secret named `github_actions_token` and paste the token as its value.

GitHub answers each dispatch with `204`; failures show in
`net._http_response`, and the owner console shows how many of the last day's
closes got a forecast. Renew the token before it expires. GitHub disables
scheduled workflows after 60 days without commits; that only stops the
fallback, because `forecast.yml` has no schedule of its own. Actions minutes
are free on public repositories.

The dashboard itself is kept awake too: Supabase starts
[`keep-awake.yml`](.github/workflows/keep-awake.yml) every 6 hours, which opens
the app in a browser and presses the wake button if it finds it asleep. The same
migration requests my [Tiketin](https://github.com/ENDUGI1/Tiketin) demo during
the day, so its free host doesn't sleep either. To stop either one, run
`select cron.unschedule('keep-btc-forecaster-awake')` or
`select cron.unschedule('keep-tiketin-awake')`.

### Monthly retrain, behind a quality gate

A second workflow ([`retrain.yml`](.github/workflows/retrain.yml)) retrains
every model on the 1st of each month. Each candidate gets the next version
(`gbm-q-v1-1h` → `gbm-q-v2-1h`) and is walk-forward tested on data it never
trained on. It has to pass the gate in [`release.py`](release.py):

- pooled hit rate above the base rate,
- above the base rate in at least 2 of the 3 test windows,
- the 80% range holding 75–85% of closes.

The ones that pass, and the test suite run against them, become a pull request
with the scores in its description. Nothing goes live until it is merged. A
merged model starts a fresh track record under its new version, so the old
model's record never gets mixed with the new one's. The replaced version is
listed under `retired` and its record stays public, frozen, under **Earlier
models** in the Track record section. Which version and file are live is data,
not code: [`models/registry.json`](models/registry.json), read on every run, so
the dashboard switches without a restart.

One-time setup: *Settings → Actions → General → Workflow permissions*, tick
**Allow GitHub Actions to create and approve pull requests**.

### Owner console

A page for the site owner only, at `?page=owner`. It is not linked from the
dashboard and stays locked until a password is set in the app's secrets. It
shows whether the scheduled job is keeping up on each timeframe (newest
forecast, how many of the last day's closes got one, closes waiting to be
scored, the last 24 hours' hit rate), sends a Telegram
test message, and lets the owner turn on RSI and MACD-cross alerts for that
browser tab, sent at most once per trigger per candle. Telegram credentials
come from the secrets, so nothing is typed into a public page.

## Features

The dashboard has six views.

**Forecast**
- **Timeframe switch**: 15m, 1h or 4h. The chart, indicators, forecast, track
  record and model card all follow it.
- **Next-candle forecast**: the chance the next close finishes higher, an
  80% range with the live price on it, and whether the call is high-conviction
  or in the coin-flip zone, explained in plain language.
- **Chart overlays** — EMA 21 / 55 / 200, Bollinger bands, and session VWAP.
- **Longer candles for context** — the chart switches to daily, weekly or monthly
  candles; those carry no forecast (see *Why no daily or longer forecast*).
- **Event-risk warning**: flags a high-impact US release (CPI, payrolls, FOMC)
  that lands within the forecast window, since the model only sees the market itself.
- **Public track record**: every forecast is logged before its candle closes
  and scored against the real close afterwards. Only the first forecast per
  close counts, and none can be edited or deleted, so the record can't be
  cherry-picked. It reports the hit rate with a 95% Wilson interval against
  the base rate (beating a coin flip is easy when the market trends), the
  high-conviction calls, how often the close lands inside the 80% range, and
  skill against a no-change baseline. Models replaced by a retrain keep their
  records, listed under Earlier models.
- **Model card**: the walk-forward results per test window, a reliability
  chart (does a stated 55% close higher 55% of the time?) next to the gap
  chance alone would produce, the result of the isotonic recalibration test,
  and a reminder once the model is old enough to need retraining.
- **Every timeframe side by side**: tested hit rate, high-conviction calls,
  calibration gap against chance and the live record for 15m, 1h and 4h in one table.
- **TradingView drill-down** — opt-in embed for manual trendline / Fibonacci
  annotation (lazy-mounted so it doesn't slow first paint).
- **Telegram alerts** — high-conviction calls and a daily brief from the
  scheduled job. Indicator alerts live on the owner console.

**Investor**, for spot holders rather than traders
- **Where the cycle stands**: distance below the all-time high, price against
  its 200-week average (ranked against every day since 2014), and the day of
  the halving cycle with the next halving dated from the current block height.
- **DCA simulator**: buy a fixed amount weekly or monthly from any start date;
  shows value, BTC accumulated, average cost, the deepest point underwater, and
  how a lump sum on day one would have done instead.
- **Smart DCA, tested**: the same plan against one that buys double while the
  price is below its 200-week average or while MVRV is below 1, compared on
  average cost and return (the rule puts in more money in total), with the
  result stated either way.
- **Halving cycles side by side**: each cycle as a multiple of its halving-day
  price, with the peak and where each stood on today's day of the cycle.
- **A day, a week, a month**: every finished calendar day, week and month since
  2014, with how often it closed higher (95% interval), the median change and the
  range 80% of them stayed in. Base rates, not forecasts.
- **Patience, measured**: for every buy day since 2014, how often holding 1 to 4
  years ended in profit, with the median and worst outcome, plus the long-term
  price, 200-week average and drawdown history.

**Market pulse**
- **Market temperature** — sentiment, valuation, leverage, and trend blended
  into one 0–100 reading.
- **Fear & Greed** — full history since 2018, with what BTC did 30 and 90 days
  after each regime.
- **MVRV valuation** — realized price, historical percentile, Mayer multiple,
  and forward returns by MVRV zone (including the "below 1" question).
- **Derivatives** — open-interest-weighted funding across venues, open
  interest, and the long/short account ratio.

**Liquidity**
- **Liquidation heatmap** — estimated levels where leveraged positions would
  be force-closed, over 3, 7, or 14 days. A model, not exchange data.
- **Order book depth** — bid/ask depth, imbalance by distance, largest walls.

**Toolkit**
- **Multi-timeframe trend** — 15m to 1W, with RSI, MACD, and EMA distance.
- **Volatility and key levels** — ATR, realized volatility, daily/weekly/
  monthly opens, prior highs and lows, 200-day SMA, session VWAP.
- **Position-size calculator** — fixed-fractional risk, margin, estimated
  liquidation, and 1R / 2R / 3R targets.

**Macro**
- **Fed policy**: the current target range and EFFR, the next FOMC decision
  with a countdown, and market-implied odds for it. The odds are computed from
  30-day Fed funds futures with the CME FedWatch method, along with the policy
  path the futures strip prices over the next 12 months.
- **This week**: high and medium impact US releases with forecast, previous,
  and a countdown to each.
- **Headlines**: Bitcoin, Fed, and macro stories from the Federal Reserve and
  crypto outlets, de-duplicated and tagged. Titles link to the source.
- **FOMC and Bitcoin**: BTC's move in the 24 hours after every Fed decision
  since 2021, compared with a normal day and split by cut, hold, and hike.

Every data source degrades on its own: if a venue is unreachable or blocked in
your region, its card says so and the rest of the page still renders.

The interface follows the **Quiet Quant design system** — single accent colour,
two typefaces, strict 4/8 pt grid, WCAG AA contrast, full
`prefers-reduced-motion` support.

## Tech stack

| Layer | Tools |
|---|---|
| Model | scikit-learn 1.6 (`HistGradientBoostingClassifier`, quantile `HistGradientBoostingRegressor`) |
| Numerical | NumPy, pandas |
| UI | Streamlit 1.52 · custom CSS module (`styles.py`) |
| Charts | Plotly 5.18 (custom Quiet Quant theme) |
| Market data | Binance public REST API · Yahoo Finance (`yfinance`) fallback |
| Context data | OKX · Hyperliquid · Bybit · CoinMetrics community API · alternative.me · blockchain.info — all public, no API keys |
| Macro data | New York Fed Markets API (FRED as the fallback) · federalreserve.gov · CME Fed funds futures (via Yahoo Finance) · ForexFactory weekly calendar · RSS from the Fed, Cointelegraph, Decrypt, The Block, Bitcoin Magazine — all public, no API keys |
| Persistence | Supabase Postgres via its REST API, behind row-level security. Local JSON file when not configured |
| Scheduling | Supabase pg_cron → GitHub Actions `workflow_dispatch`, every 15 minutes |
| Testing | pytest · GitHub Actions |
| Notifications | Telegram Bot API (alerts and the daily brief) |

Every dependency is pinned in `requirements.txt`. The model is a pickle, so
it only loads under the scikit-learn, joblib and NumPy versions it was trained
with: bump them deliberately, retrain, run the tests, commit.

## Quick start

```bash
git clone https://github.com/ENDUGI1/bitcoin-lstm-predictor.git
cd bitcoin-lstm-predictor

# create a virtualenv (recommended)
python -m venv .venv

# activate it
#   Windows (PowerShell):
.venv\Scripts\Activate.ps1
#   macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Without configuration, forecasts are logged to a local `prediction_log.json`.
To keep a permanent track record, create a Supabase project, apply
`supabase/migrations/`, and copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` with your project URL and **publishable** key. On
Streamlit Cloud, paste the same section into *App settings → Secrets*. The
row-level security policies only let that key add forecasts and record each
outcome once. The optional `[owner]` and `[telegram]` sections in the same file
unlock the owner console.

To run the tests (offline, about 10 s):

```bash
pip install -r requirements-dev.txt
pytest
```

To retrain a forecaster (a few minutes each; the 15-minute model downloads
~89,000 candles from Binance):

```bash
python scripts/train_forecaster.py
```

To try the scheduled job locally without touching the database or Telegram
(it prints the messages instead):

```bash
python scripts/run_forecast_job.py --dry-run --brief
```

That trains the 15-minute model; pass `--timeframe 1h`, `--timeframe 4h` or
`--timeframe all` for the others. Each run does the walk-forward test, trains
the final model on everything, and overwrites the live artifact with its model
card, which suits experiments. To make a release instead, add `--release`: each
model gets the next version and file name, has to pass the quality gate, and
only then replaces the live one in `models/registry.json`. The monthly workflow
does exactly that.

Open `http://localhost:8501`. If the page hangs on first load and you've had
Streamlit running on this port before, the cause is almost always a stale
browser service-worker or extension blocking the Plotly bundle. Two quick
workarounds:

- Use a different port: `streamlit run app.py --server.port 8888`
- Or open the URL in a fresh browser (Edge, Firefox, or Chrome incognito)

## Project structure

```
.
├── app.py                            # Streamlit entry point: forecast view, sidebar, view switcher
├── forecaster.py                     # Features, model, walk-forward evaluation — no UI
├── timeframes.py                     # 15m / 1h / 4h training settings; live version + file from models/registry.json
├── release.py                        # Quality gate a retrained model must pass — pure checks
├── forecast_view.py                  # Forecast card, model card, reliability chart — rendering only
├── scoreboard.py                     # Testing vs live scores for every timeframe — no UI
├── forecast_job.py                   # Scheduled job: log, score, alert, daily brief — no UI
├── briefing.py                       # Telegram alert and daily brief text — pure functions
├── telegram_client.py                # Telegram Bot API transport
├── owner.py                          # Owner console: access, job health, indicator triggers — no UI
├── owner_view.py                     # Owner console page (?page=owner) — rendering only
├── market_intel.py                   # Market data + maths (fetchers, indicators, stats, models) — no UI
├── intel_views.py                    # Market pulse, Liquidity, Toolkit views — rendering only
├── investor.py                       # DCA (plain and valuation-weighted), drawdowns, holding periods, cycles — pure maths
├── investor_view.py                  # Investor view — rendering only
├── track_record.py                   # Forecast storage, verification against real closes, statistics — no UI
├── track_record_view.py              # Track record section — rendering only
├── macro.py                          # Fed policy, FOMC odds, calendar, headlines, FOMC reactions — no UI
├── macro_view.py                     # Macro view + forecast event-risk warning — rendering only
├── styles.py                         # Quiet Quant: tokens, CSS, Plotly theme, components, SVG icons
├── config.py                         # Model + app parameters
├── models/                           # One forecaster (.joblib) + model card (.json) per timeframe; registry.json
├── docs/hero.png                     # README screenshot
├── scripts/train_forecaster.py       # Reproducible training and walk-forward evaluation
├── scripts/run_forecast_job.py       # Runs the scheduled job (GitHub Actions entry point)
├── scripts/keep_awake.py             # Opens the dashboard so Streamlit Cloud doesn't put it to sleep
├── supabase/migrations/              # Track record schema, row-level security, the 15-minute scheduler
├── requirements.txt                  # Pinned runtime dependencies
├── requirements-dev.txt              # + test tooling
├── pytest.ini
├── tests/                            # Offline unit tests + shipped-model checks
├── .github/workflows/tests.yml       # CI: install pinned deps, compile, test
├── .github/workflows/forecast.yml    # The job: log, score, alert; daily brief (started by Supabase pg_cron)
├── .github/workflows/forecast-schedule.yml  # Fallback: GitHub's own 15-minute schedule
├── .github/workflows/keep-awake.yml  # Every 6 hours: visit the dashboard (started by Supabase pg_cron)
├── .github/workflows/retrain.yml     # Monthly: retrain, gate, test, open a pull request
└── .streamlit/
    ├── config.toml                   # Streamlit theme + server config
    └── secrets.toml.example          # Shape of the Supabase, owner and Telegram secrets
```

## Design system — Quiet Quant

The visual layer is defined in a single module (`styles.py`) so every token
lives in one place and is referenced by both CSS variables and the Plotly
theme dict.

- **Palette** — cool-neutral charcoal scale + one clay accent (`#E07856`).
  Direction (up / down) uses a **steel blue / muted rose** pair, checked to
  stay distinguishable under common colour-vision deficiencies, never
  saturated neon. No `#00FF88` / `#FF3B69` anywhere.
- **Typography** — Manrope (display + body, 400 → 800) + JetBrains Mono
  (numbers, labels, axis ticks). Tabular figures enforced globally.
- **Grid** — 4 / 8 / 12 / 16 / 20 / 24 / 32 / 40 / 48 / 64 px.
- **Motion** — `cubic-bezier(0.4, 0, 0.2, 1)`, 120 / 200 / 350 ms tokens.
- **Contrast** — `text-primary` on `surface-base` ≈ 16:1 · `text-muted` ≈
  5.8:1 · accent ≈ 5.1:1 — all pass WCAG AA.

## Reading the numbers

Walk-forward testing avoids look-ahead, but the settings were still chosen by
looking at past windows. The live **Track record** section is the real test:
every number there comes from forecasts made before the candle closed. Read the
hit rate against its interval and the base rate, not on its own.

## Disclaimer

Short-horizon forecasts on cryptocurrency are inherently noisy. The model is blind
to news and macroeconomic events: its whole input is recent candles and Binance
order flow. Treat the output as **one input among many**, never as financial
advice. This project exists for educational and research purposes only.

## Author

**Ahmad Nur Fauzan**
