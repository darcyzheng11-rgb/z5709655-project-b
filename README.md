# FinTech Project - Part B

## Horizon product concept

Horizon is an educational investor workspace built around a simple principle:
understand companies and the available evidence before investing. The current
prototype connects five stages of that journey: a clearly labelled company
research prototype, plain-language financial education, lagged sector-sentiment
analytics, out-of-sample portfolio comparison and session-only paper trading.

The implemented product uses verified project tickers, sectors, precomputed fund
results and historical headline sentiment. Live financial statements, SEC/EDGAR
integration, real-time company news and live execution are future roadmap items;
the app does not claim that they are currently connected.

> FIRST: rename this folder to <yourZID>_projectB (for example z1234567_projectB)
> and move it into fins-agent/fins2026/. The folder name carrying your zID is your
> submission.

Part B: funds, sentiment, and the app (DFF Stations 3-4). This folder is also your
public GitHub repository; the app entrypoint is streamlit_app.py at the root.

## How to run

    pip install -r requirements.txt -r requirements-dev.txt   # dev adds nltk (VADER)
    python scripts/run_part_b.py            # reproduces your results into results/
    streamlit run streamlit_app.py          # runs the app locally

Load raw data through src/data_access.py (see context/DATA_GUIDE.md); never commit
raw data. The deployed app, by contrast, reads your precomputed artifacts from
results/ - those ARE committed.

## What is here

- streamlit_app.py    the app entrypoint (repo root)
- .streamlit/         app config
- PROJECT_BRIEF.md    the full assignment brief for your course (read this first)
- src/                your code (data_access is provided; portfolios/sentiment/fusion are yours)
- scripts/            runnable scripts that reproduce your results
- results/            your outputs: figures in results/figures/, tables in results/tables/, app data artifacts in results/data/
- context/            provided data guide and project context (do not edit)
- report/             your report - see report/OUTLINE.md (author in Word, submit report.pdf)
- ai/                 your prompt logs and AI notes
- requirements-dev.txt build/repro-only deps (nltk); keep them out of the deployed app
- AGENTS.md / CLAUDE.md   replace the stub for your tool (you need just one) with your own

## Deploy + hand in

This folder is its own GitHub repo, independent of fins-agent. Your AI agent can run
the check and push the repo; the browser deploy is yours (it needs your login). See
PROJECT_BRIEF.md Appendix D and docs/STUDENT_DEPLOY.md (in this folder). In short:

    python scripts/check_handin.py        # your agent can run this
    # commit your precomputed app artifacts under results/ (the app reads them)
    # git init in this folder, then push the contents to a NEW private GitHub repo

Then YOU connect the repo on share.streamlit.io (entrypoint streamlit_app.py). At
hand-in, make the repo PUBLIC, submit the live URL + repo link, and also zip this
whole folder and upload the zip to Moodle.
# Project B — Combined equity + crypto fund milestone

This milestone builds two long-only combined funds from 50 US equities and 10
cryptocurrencies: equal weight and minimum variance. Run it from the project root:

```bash
python scripts/run_part_b.py
```

The script writes `results/data/fund_returns.csv`,
`results/data/fund_weights.csv`, `results/tables/performance_metrics.csv`, and
four report-ready charts in `results/figures/`.

## Backtest assumptions

- Adjusted-close daily returns are calculated separately on each asset's own
  calendar. Crypto returns are then reindexed to equity dates, so price levels
  are never incorrectly differenced across calendars.
- The combined fund trades on equity trading dates; performance is therefore
  annualised using 252 observations per year.
- Each first trading day of a calendar month, weights are estimated only from the
  previous 252 complete trading-day returns and applied starting that day. This
  is a rolling, monthly walk-forward out-of-sample backtest with no look-ahead.
- Equal weight assigns 1/60 to each asset. Minimum variance is fully invested,
  long-only, and uses a small covariance ridge for numerical stability.
- Sharpe uses a zero risk-free rate. Transaction costs, fees, and taxes are zero.

## Sentiment and fusion assumptions

- Exact duplicate headlines are removed using ticker, original date, and title.
  Each headline is mapped to the same or next equity trading day. Casing,
  punctuation and negation are retained for VADER's rules.
- Standard VADER is the baseline. FinVADER is the improved model and combines
  VADER with the official SentiBigNomics (scaled by 0.1) and Henry lexicons.
- Headlines are averaged to ticker-day scores, then tickers are equally weighted
  within sectors. A ticker-day without news is neutral (zero), preventing firms
  with more news from receiving larger sector-index weights.
- The fusion applies a moderate 0.5 FinVADER tilt only within the equity sleeve of
  the minimum-variance fund. Crypto and total equity sleeve weights are preserved.
  A score aligned to trading day t is usable only after t, so every monthly target
  uses the latest signal strictly before its rebalance date.
