# AGENTS.md — Project B working instructions

## Scope and source of truth

- Work only inside `z5709655_projectB`. Do not edit the course repository,
  Project A, sibling student folders, or unrelated files.
- Read and follow `PROJECT_BRIEF.md` before making substantive changes. Also use
  the provided files in `context/` for the data schema, calendars, known traps,
  and verification expectations.
- Keep each change within the student's requested milestone. Do not silently add
  methods, data sources, features, or claims outside that scope.
- Load the supplied datasets through `src/data_access.py`. Never commit raw data,
  secrets, API keys, or laptop-specific paths.

## Portfolio and calendar integrity

- Preserve the walk-forward, out-of-sample design. Portfolio weights must use
  only observations strictly before the return to which those weights apply.
- Rebalance monthly using the first observed equity trading day of each month and
  retain the documented 252-trading-day estimation window unless the student
  explicitly approves a different specification.
- Calculate equity and crypto returns separately on their native calendars.
  Calculate crypto daily returns before aligning them to the equity trading
  calendar. Never merge price levels first and then calculate returns.
- The combined fund is evaluated on the equity trading calendar and annualised
  with 252 periods per year. State the zero risk-free rate and zero transaction
  cost assumptions wherever the results are interpreted.
- Keep portfolio constraints and fallback behaviour explicit. Validate that all
  published target weights are finite, non-negative where required, and sum to
  one within numerical tolerance.

## Sentiment and fusion integrity

- Preserve headline casing, punctuation and negation when using VADER rules.
  Remove only exact duplicate headlines and map each headline to the same or next
  equity trading day.
- Standard VADER is the baseline. FinVADER is the finance-domain comparison using
  its documented SentiBigNomics and Henry lexicons.
- Treat missing ticker-day news as neutral for the equal-weight sector index, as
  currently documented. Keep ticker-day aggregation separate from sector-level
  aggregation so high-news-volume firms do not receive larger sector weights.
- Prevent sentiment look-ahead. A headline aligned to trading day `t` may first
  affect a portfolio decision after `t`; rebalance weights must use a sentiment
  observation strictly earlier than the rebalance date.
- Keep the sentiment tilt at its pre-specified strength of `0.5`. Do not tune the
  tilt after observing portfolio performance or search for a value that improves
  the backtest.
- Retain and report negative results honestly. The existing simple FinVADER tilt
  slightly underperformed its minimum-variance base portfolio. Do not hide,
  relabel, selectively remove, or overstate that result.

## Streamlit and product claims

- The deployed Streamlit app must load precomputed CSV and figure artifacts from
  `results/`. Do not run portfolio optimisation, download NLTK resources, score
  headlines, or recompute the full backtest inside the app.
- Keep the required investor journey prominent: compare funds, set an allocation,
  inspect a fund fact sheet, and explore the sentiment analytics.
- Paper trading and company research are prototypes, not live services. Do not
  invent live company financial data, prices, news, analyst research, executions,
  or integrations. Label unavailable financial-statement fields and future
  features clearly; never claim a roadmap item is implemented.
- Historical simulations are not forecasts or financial advice. Maintain visible
  limitations and prototype notices in investor-facing pages.

## Verification and AI transparency

- After every meaningful change, run `pytest` and
  `python scripts/check_handin.py`. For Streamlit work, also exercise every
  sidebar route and material interactive state with Streamlit UI tests.
- Check generated tables for missing values, date coverage and expected schemas.
  Check portfolio weight sums, the first live date, and all required exact output
  filenames. Visually inspect important figures before using them in the report.
- Treat AI output as a draft. Do not accept a number, interpretation, citation or
  claim until it can be traced to project data, executed code, or an opened
  authoritative source.
- Record material AI work in `ai/`: the student's prompt, the AI response or
  proposed approach, errors or weak assumptions found, commands and checks run,
  and the student's corrections and reasons. The log must distinguish AI output
  from decisions reviewed and accepted by the student.
- Never fabricate a successful test, data result, source, correction, deployment,
  or student review. Report remaining warnings and failures explicitly.
