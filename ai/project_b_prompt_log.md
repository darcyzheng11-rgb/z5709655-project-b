# Project B AI workflow log

## Scope and responsibility

AI assisted with code implementation, debugging, test design, interface drafting,
and this workflow-log draft. The student set the product direction and scope
through the prompts, reviewed the delivered outputs and summaries, and requested
focused corrections to the investor journey and research claims. The student is
responsible for checking the final project, writing the report in their own words,
and making the final economic interpretation.

This log records only work evidenced by the project conversation, executed checks,
current files, and generated results. It does not claim that the student manually
recalculated observations or reviewed code line by line. At the time of writing,
the Project B folder appears as an untracked directory (`?? ./`) within the parent
repository, so a conventional tracked `git diff` is not available as evidence.

## 1. Combined equity-plus-crypto walk-forward backtest

### Task or prompt

The student requested the first mandatory milestone only: a reproducible combined
equity-plus-crypto walk-forward out-of-sample backtest with equal weight and
minimum variance, no look-ahead, monthly rebalancing, correct calendars, required
CSV files and portfolio figures. The student also asked for simple, clearly
documented assumptions and explicitly excluded sentiment and app work at this
stage.

### What AI produced

AI implemented `src/portfolios.py` and expanded `scripts/run_part_b.py` to:

- compute separate adjusted-close return panels for equities and crypto;
- calculate crypto returns on the native seven-day/approximately 365-day calendar
  before selecting equity trading dates;
- build a 60-asset combined panel on the equity trading calendar;
- rebalance on the first observed equity trading day of each month;
- use the preceding 252 complete return observations at each rebalance;
- create an equal-weight fund and a fully invested, long-only minimum-variance
  fund with a small covariance ridge and an equal-weight optimiser fallback;
- calculate CAGR-style annualised return, annualised volatility, zero-rate Sharpe,
  maximum drawdown and growth of one dollar; and
- save the required returns, weights, metrics and portfolio figures.

### How it was tested

The script was compiled and run end to end. Artifact checks confirmed 753 live
out-of-sample days, 36 monthly rebalances per fund, non-negative weights, and a
maximum weight-sum error of approximately `4e-15`. The first live date was
confirmed as `2021-01-04`, after the 252-observation initial estimation period.
`pytest` passed after the hosted course data became available.

### What was incorrect, incomplete, surprising or risky

The first execution used `python`, which was unavailable on the machine; it was
rerun with `python3`. The first data build also failed because network access to
the hosted course ZIP was restricted. After explicit network permission, the data
loaded. Figure generation initially produced no PNGs because Matplotlib selected
an unsuitable interactive backend in the non-interactive environment.

Look-ahead and calendar handling were the main methodological risks. Computing
returns after joining price levels would have created incorrect crypto returns,
and including the current rebalance-day return in the covariance window would
have introduced look-ahead.

### Student direction or correction and why

The student's prompt fixed the required scope and methods: combined assets, two
simple methods, monthly out-of-sample evaluation, and no sentiment yet. No separate
student-authored code correction was recorded. AI corrected the execution issues
by using `python3`, obtaining data access, setting Matplotlib to the `Agg` backend,
and verifying that the estimation slice excluded the current day. The assumptions
were documented in `README.md` so they could be audited rather than implied.

## 2. VADER, FinVADER and the sector sentiment index

### Task or prompt

The student then requested completion of `sentiment.py` using standard VADER as a
baseline and FinVADER as the improved finance-domain model, together with
`sector_sentiment_index.csv` and the required sentiment figures.

### What AI produced

AI implemented headline alignment, scoring and aggregation:

- timezone-aware headline dates were normalised and mapped to the same or next
  equity trading day;
- exact duplicates were removed using ticker, original headline date and title;
- casing, punctuation and negation were retained;
- standard VADER and FinVADER compound scores were calculated for 146,830 aligned,
  deduplicated headlines;
- headline scores were averaged to ticker-day scores;
- missing ticker-days were set to neutral zero; and
- the sector index equally weighted tickers, rather than headlines, so firms with
  more news did not receive larger sector weights.

The resulting `sector_sentiment_index.csv` contains 10,060 sector-date rows: ten
sectors across 1,006 equity trading dates. AI also generated the sector time-series
and VADER-versus-FinVADER comparison figures and table.

### How it was tested

A deterministic synthetic test confirmed that a Saturday headline mapped to the
following Monday. Tests also confirmed neutral treatment for a missing ticker-day
and the resulting equal-weight sector average. Full artifacts were checked for
expected dimensions, sector coverage and missing values. The sector figure was
opened and visually inspected during the AI session.

### What was incorrect, incomplete, surprising or risky

FinVADER's upstream package supports Python 3.8–3.11 and pins an older NLTK
version, while the local machine used Python 3.13. AI inspected the package rather
than pretending the dependency was compatible, then used the official
SentiBigNomics and Henry lexicons through the package for the offline build. The
deployed app reads precomputed results and does not import FinVADER or NLTK.

The important unexpected result was that FinVADER did not reduce the neutral
share. VADER classified `49.57%` of headlines as neutral under the `|compound| <
0.05` rule, while FinVADER classified `61.45%` as neutral. FinVADER's mean compound
score was also lower (`0.0692` versus `0.1056`). Therefore it would be incorrect to
claim that the finance lexicon improved non-neutral coverage in this dataset.

### Student direction or correction and why

The student chose VADER as the baseline and FinVADER as the comparison model. No
manual student correction to the scoring code was recorded. AI retained the
unexpected neutral-share result and reported it directly rather than rewriting it
as an improvement. The student remains responsible for the final explanation of
why this conservative scoring pattern matters economically.

## 3. Portfolio and sentiment fusion

### Task or prompt

The same student request asked AI to complete `fusion.py` and combine the existing
portfolio with sentiment.

### What AI produced

AI implemented a pre-specified `0.5` FinVADER tilt to the equity sleeve of the
minimum-variance portfolio. Each equity multiplier was based on the bounded
sentiment score. The equity sleeve was renormalised to its original total, while
crypto weights were left unchanged. For each monthly rebalance, the signal lookup
used a date strictly earlier than the rebalance date. Thus a headline aligned to
day `t` could first affect a later decision.

### How it was tested

Synthetic tests confirmed that sentiment dated on the rebalance day produced no
tilt, while a prior-day signal changed the intended equity weight. Tests confirmed
that crypto weights were unchanged, equity and crypto sleeve totals were preserved,
all weights remained non-negative, and each portfolio summed to one. The full
before-versus-after growth figure and metrics table were generated and inspected.

### What was incorrect, incomplete, surprising or risky

The main risks were accidental same-day use of news, changing the base fund's
crypto allocation, and tuning the tilt after seeing results. The result was
negative: the minimum-variance fund returned `5.60%` annualised with volatility
`12.79%`, Sharpe `0.438` and maximum drawdown `-15.64%`; the FinVADER-tilted version
returned `5.42%`, volatility `12.78%`, Sharpe `0.424` and maximum drawdown
`-15.74%`.

### Student direction or correction and why

No prompt authorised a parameter search, and no post-result tilt tuning was
performed. No separate student manual correction was recorded. AI retained the
fixed `0.5` specification and reported that the fusion slightly underperformed.
This follows the brief, which accepts an honestly evaluated negative fusion result.

## 4. Streamlit investor journey

### Task or prompt

The student first requested a professional multi-page dashboard with Home, Funds,
Research, Learn, Paper Trading and About pages. The student later explicitly asked
for an audit against `PROJECT_BRIEF.md`, focusing on the required investor journey,
and identified missing Sentiment and fund-allocation sections. The correction
prompt required fund comparison before fact-sheet selection, clearer research
prototype labels, and Paper Trading to remain secondary.

### What AI produced

AI redesigned `streamlit_app.py` with a custom Northstar design system and cached
precomputed artifacts. The corrected mandatory journey is now:

1. compare all funds in one metrics table;
2. allocate percentages across funds, with an exact 100% check;
3. view blended historical growth and return, volatility, Sharpe and drawdown;
4. open an individual fund fact sheet and required exhibits; and
5. explore a dedicated Sentiment page with sector selection, model selection,
   a one-trading-day decision lag, coverage statistics and existing figures.

Research uses the verified ticker universe, sector mapping and latest target
weights. Paper Trading remains an optional final navigation item.

### How it was tested

Streamlit's testing API exercised Home, Funds, Sentiment, Research, Learn, About
and Paper Trading. It tested the valid default allocation, an invalid allocation
that did not total 100%, sector selection, the fund tables and a paper-trading buy
interaction. All routes completed without Streamlit exceptions.

### What was incorrect, incomplete, surprising or risky

The initial dashboard omitted a dedicated Sentiment page and fund allocation,
despite both being required by the brief. It also placed the all-fund comparison
after the selected fund fact sheet. The first Research prototype generated stable
but invented illustrative financial values. Although labelled placeholders, those
numbers could still be mistaken for company data and were unnecessary.

### Student direction or correction and why

This correction was explicitly student-directed through the audit prompt. The
student required the missing required journey to take priority over optional Paper
Trading and required invented company values to be removed. AI reordered the Funds
page, added allocation and Sentiment, removed the fabricated values, and replaced
them with `Not connected` future fields plus visible notices that live statements
and company news are outside the implementation.

## 5. Verification, hand-in checks and AI governance

### Task or prompt

Across the milestones, the student repeatedly required `pytest`,
`scripts/check_handin.py`, output reporting and preservation of model integrity.
The student later requested project-specific `AGENTS.md` instructions and this
truthful workflow log.

### What AI produced

AI added deterministic sentiment/fusion tests and project instructions covering
scope, native calendars, no-look-ahead, precomputed app artifacts, fixed sentiment
tilt, negative-result reporting and prototype claims. Required artifacts were
saved under `results/`, and no raw hosted data was committed.

### How it was tested

The recorded verification included:

- `pytest`: five tests passed after network access allowed the course-data smoke
  test to download the hosted ZIP;
- Streamlit UI tests for every page and material interactive states;
- weight-integrity checks for non-negativity, sleeve preservation and sums of one;
- artifact schema, missing-value, date-range and row-count checks;
- visual inspection of the sector sentiment and fusion figures;
- `git diff --check`, which passed; and
- `python scripts/check_handin.py`, which reached 22 checks passed after replacing
  the starter `AGENTS.md`.

### What was incorrect, incomplete, surprising or risky

Some test runs initially failed because network access was restricted, not because
the local logic failed. Pytest also emitted a non-fatal cache warning because it
could not write the parent repository's `.pytest_cache`. Before `AGENTS.md` was
replaced, `check_handin.py` correctly failed the starter-placeholder check. The
report remains absent, so the checker still issues a `report/report.pdf` reminder.

### Student direction or correction and why

The student explicitly requested a truthful project-specific `AGENTS.md`, including
no look-ahead, no after-the-fact tilt tuning, honest negative results, no invented
live financial data, repeated testing and transparent prompt/error/correction
records. AI replaced only `AGENTS.md`; `CLAUDE.md` was left unchanged as requested.
The student must still perform the final submission review, write and export the
report, confirm deployment, and decide how to interpret the evidence in the final
assessment.
