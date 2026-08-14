"""A lightweight, multi-page dashboard for the Systematic Funds prototype.

The deployed app reads precomputed artifacts only. Portfolio construction,
sentiment scoring, and backtesting remain in the offline build pipeline.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "results" / "data"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
STARTING_CAPITAL = 100_000.0
SECTOR_TICKERS = {
    "Tech": ["NVDA", "AMD", "INTC", "QCOM", "ADBE"],
    "Financials": ["GS", "MS", "WFC", "V", "USB"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "OXY"],
    "Consumer": ["DIS", "WMT", "NKE", "SBUX", "KO"],
    "Industrials": ["GE", "BA", "CAT", "UPS", "MMM"],
    "Healthcare": ["MRK", "ABBV", "AMGN", "GILD", "ABT"],
    "Comm": ["T", "CMCSA", "TMUS", "EA", "TTWO"],
    "Materials": ["SHW", "NEM", "DOW", "NUE", "DD"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP"],
    "RealEstate": ["AMT", "O", "PLD", "CCI", "PSA"],
}
TICKER_SECTOR = {ticker: sector for sector, tickers in SECTOR_TICKERS.items() for ticker in tickers}

st.set_page_config(
    page_title="Horizon | Understand Before You Invest",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --navy:#0B1739; --blue:#275DAD; --cyan:#4CC9F0; --ink:#172033; --muted:#64748B; }
    .stApp { background: #F6F8FC; color: var(--ink); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #08142F 0%, #10244D 100%); }
    [data-testid="stSidebar"] * { color: #EAF1FF; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: .62rem .75rem; border-radius: .65rem; margin-bottom: .2rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.09); }
    .block-container { max-width: 1260px; padding-top: 2rem; padding-bottom: 4rem; }
    .hero {
        padding: 2.2rem 2.4rem; border-radius: 1.25rem; color: white;
        background: radial-gradient(circle at 85% 15%, #2A6FDB 0%, #142C61 44%, #08142F 100%);
        box-shadow: 0 18px 45px rgba(8,20,47,.16); margin-bottom: 1.5rem;
    }
    .hero-kicker { color:#8EE5FF; font-weight:700; letter-spacing:.12em; font-size:.78rem; }
    .hero h1 { color:white; font-size:2.45rem; margin:.4rem 0 .75rem; line-height:1.1; }
    .hero p { color:#D8E5FF; max-width:760px; font-size:1.05rem; margin:0; }
    .section-label { color:var(--blue); font-weight:700; letter-spacing:.08em; font-size:.75rem; }
    .feature-card {
        background:white; border:1px solid #E5EAF3; border-radius:1rem;
        padding:1.2rem 1.25rem; min-height:155px; box-shadow:0 7px 22px rgba(20,44,97,.05);
    }
    .feature-card h3 { margin:.25rem 0 .45rem; font-size:1.05rem; }
    .feature-card p { color:var(--muted); margin:0; font-size:.92rem; line-height:1.55; }
    [data-testid="stMetric"] {
        background:white; border:1px solid #E5EAF3; border-radius:.9rem;
        padding:1rem 1.1rem; box-shadow:0 6px 18px rgba(20,44,97,.045);
    }
    [data-testid="stMetricLabel"] { color:var(--muted); }
    [data-testid="stMetricValue"] { color:var(--navy); }
    .disclaimer { color:var(--muted); font-size:.82rem; line-height:1.45; }
    .pill { display:inline-block; color:#195C45; background:#E6F7F0; padding:.25rem .6rem; border-radius:99px; font-size:.75rem; font-weight:700; }
    div[data-testid="stDataFrame"] { border:1px solid #E5EAF3; border-radius:.8rem; overflow:hidden; }
    .stButton > button { border-radius:.65rem; font-weight:650; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the precomputed portfolio and sentiment artifacts used by the app."""
    returns = pd.read_csv(DATA_DIR / "fund_returns.csv", parse_dates=["date"]).set_index("date")
    metrics = pd.read_csv(TABLES_DIR / "performance_metrics.csv")
    weights = pd.read_csv(DATA_DIR / "fund_weights.csv", parse_dates=["rebalance_date"])
    sentiment = pd.read_csv(DATA_DIR / "sector_sentiment_index.csv", parse_dates=["date"])
    return returns, metrics, weights, sentiment


def pct(value: float) -> str:
    return f"{value:.1%}"


def metrics_table(metrics: pd.DataFrame) -> None:
    display = metrics[["fund", "annualized_return", "annualized_volatility", "sharpe_ratio", "max_drawdown"]].copy()
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "fund": "Fund",
            "annualized_return": st.column_config.NumberColumn("Annualized return", format="percent"),
            "annualized_volatility": st.column_config.NumberColumn("Annualized volatility", format="percent"),
            "sharpe_ratio": st.column_config.NumberColumn("Sharpe", format="%.2f"),
            "max_drawdown": st.column_config.NumberColumn("Maximum drawdown", format="percent"),
        },
    )


def blended_metrics(daily_returns: pd.Series) -> dict[str, float]:
    """Calculate app-display metrics from a user-selected return blend."""
    growth = (1.0 + daily_returns).cumprod()
    annual_return = growth.iloc[-1] ** (252 / len(daily_returns)) - 1.0
    annual_volatility = daily_returns.std(ddof=1) * (252 ** 0.5)
    drawdown = growth / growth.cummax() - 1.0
    return {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": annual_return / annual_volatility if annual_volatility > 0 else 0.0,
        "max_drawdown": drawdown.min(),
    }


def page_header(kicker: str, title: str, copy: str) -> None:
    st.markdown(f'<div class="section-label">{kicker.upper()}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(copy)


def render_home(returns: pd.DataFrame, metrics: pd.DataFrame, weights: pd.DataFrame) -> None:
    best = metrics.loc[metrics["sharpe_ratio"].idxmax()]
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">HORIZON INVESTOR WORKSPACE</div>
          <h1>Understand the company. Compare the evidence. Then invest.</h1>
          <p>Build financial knowledge, explore company-research concepts and news sentiment, compare transparent multi-asset funds, and practise decisions without real-money risk.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Systematic funds", f"{metrics['fund'].nunique()}")
    k2.metric("Best OOS Sharpe", f"{best['sharpe_ratio']:.2f}", best["fund"].replace("Combined ", ""))
    k3.metric("Assets in universe", f"{weights['ticker'].nunique()}", "50 equities + 10 crypto")
    k4.metric("Live backtest", f"{len(returns):,} days", f"through {returns.index.max():%b %Y}")

    st.markdown("### From company understanding to portfolio decisions")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="feature-card"><span class="pill">01 · UNDERSTAND</span><h3>Research and learn</h3><p>Start with a company’s sector and portfolio role, then build the financial language needed to interpret future verified statements.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="feature-card"><span class="pill">02 · COMPARE</span><h3>Evidence before allocation</h3><p>Explore lagged news sentiment and compare equal-weight, minimum-variance and sentiment-augmented funds using out-of-sample evidence.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="feature-card"><span class="pill">03 · PRACTISE</span><h3>Paper decisions</h3><p>Test allocations and session-only virtual orders before considering real capital, with limitations shown throughout the journey.</p></div>', unsafe_allow_html=True)
    st.info("Horizon is an educational prototype. Results are historical simulations, not forecasts or investment advice.")


def render_funds(returns: pd.DataFrame, metrics: pd.DataFrame, weights: pd.DataFrame) -> None:
    page_header("Portfolio lab", "Systematic Funds", "Compare precomputed out-of-sample strategies and inspect their latest allocations.")
    st.markdown("### Compare all funds")
    st.caption("Review the full out-of-sample metrics table before choosing an individual fact sheet.")
    metrics_table(metrics)

    st.markdown("### Build a fund allocation")
    st.caption("Set a percentage for each available fund. The blend is calculated from the same precomputed out-of-sample daily returns.")
    funds = list(returns.columns)
    default_allocations = [34, 33, 33]
    allocation_columns = st.columns(len(funds))
    allocations = {}
    for index, (column, fund) in enumerate(zip(allocation_columns, funds)):
        with column:
            allocations[fund] = st.number_input(
                fund.replace("Combined ", ""),
                min_value=0,
                max_value=100,
                value=default_allocations[index] if index < len(default_allocations) else 0,
                step=1,
                key=f"allocation_{index}",
                help="Percentage of the blended virtual portfolio.",
            )
    allocation_total = sum(allocations.values())
    if allocation_total != 100:
        st.error(f"Allocations currently total {allocation_total}%. Adjust them to exactly 100% to view the blend.")
    else:
        allocation_weights = pd.Series(allocations, dtype=float) / 100.0
        blended_returns = returns.mul(allocation_weights, axis="columns").sum(axis=1)
        blend_growth = (1.0 + blended_returns).cumprod().rename("Blended growth of $1")
        blend = blended_metrics(blended_returns)
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Blend annualized return", pct(blend["annual_return"]))
        b2.metric("Blend annualized volatility", pct(blend["annual_volatility"]))
        b3.metric("Blend Sharpe", f"{blend['sharpe']:.2f}")
        b4.metric("Blend maximum drawdown", pct(blend["max_drawdown"]))
        st.line_chart(blend_growth, height=300, y_label="Growth of $1")
    st.info("Allocation simulator only. Historical blended results are not forecasts or personal financial advice.")

    st.markdown("---")
    st.markdown("### Open a fund fact sheet")
    selected = st.selectbox("Choose a fund", metrics["fund"].tolist())
    row = metrics.loc[metrics["fund"].eq(selected)].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annualized return", pct(row["annualized_return"]))
    m2.metric("Annualized volatility", pct(row["annualized_volatility"]))
    m3.metric("Sharpe ratio", f"{row['sharpe_ratio']:.2f}")
    m4.metric("Maximum drawdown", pct(row["max_drawdown"]))

    st.markdown("#### Selected fund growth")
    selected_growth = (1.0 + returns[selected]).cumprod().rename("Growth of $1")
    st.line_chart(selected_growth, height=320, y_label="Growth of $1")

    latest_date = weights["rebalance_date"].max()
    latest = weights.loc[(weights["fund"] == selected) & (weights["rebalance_date"] == latest_date)].nlargest(10, "weight")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### Current leading holdings")
        holdings = latest[["ticker", "weight"]].copy()
        holdings["weight"] = holdings["weight"].map(lambda x: f"{x:.2%}")
        st.dataframe(holdings, hide_index=True, width="stretch")
    with right:
        st.markdown("#### Methodology snapshot")
        st.write(f"**Method:** {str(row['method']).replace('_', ' ').title()}")
        st.write(f"**Estimation window:** {int(row['estimation_window_days'])} trading days")
        st.write("**Rebalancing:** First trading day of each month")
        st.write("**Risk-free rate:** 0% · **Transaction costs:** 0%")

    st.markdown("### Required portfolio exhibits")
    t1, t2, t3 = st.tabs(["Growth of $1", "Drawdown", "Weights over time"])
    with t1:
        st.image(str(FIGURES_DIR / "growth_of_1.png"), width="stretch")
    with t2:
        st.image(str(FIGURES_DIR / "drawdown.png"), width="stretch")
    with t3:
        st.image(str(FIGURES_DIR / "weights_over_time.png"), width="stretch")

def render_sentiment(sentiment: pd.DataFrame) -> None:
    page_header("News intelligence", "Sector Sentiment", "Explore the financial-news signal separately from portfolio performance.")
    st.info("Sentiment is a noisy proxy for investor attention—not a forecast. For investable use, headline information aligned to trading day t is lagged and can first affect a portfolio on t+1.")
    sectors = sorted(sentiment["sector"].unique())
    selected_sectors = st.multiselect("Select sectors", sectors, default=["Tech", "Financials", "Energy"])
    model = st.radio("Sentiment model", ["FinVADER", "VADER baseline"], horizontal=True)
    score_column = "finvader_sentiment" if model == "FinVADER" else "vader_sentiment"
    if not selected_sectors:
        st.warning("Select at least one sector to display the sentiment index.")
    else:
        selected = sentiment.loc[sentiment["sector"].isin(selected_sectors), ["date", "sector", score_column]].copy()
        # Shift each sector by one observed equity trading day: this is the score
        # available for a decision on date t, not same-day headline information.
        selected["lagged_sentiment"] = selected.groupby("sector")[score_column].shift(1)
        chart = selected.pivot(index="date", columns="sector", values="lagged_sentiment")
        st.markdown("#### Lagged daily sentiment index")
        st.line_chart(chart, height=390, y_label="Equal-weight ticker sentiment")
        coverage = (
            sentiment.loc[sentiment["sector"].isin(selected_sectors)]
            .groupby("sector", as_index=False)
            .agg(average_tickers_with_news=("ticker_coverage", "mean"), headlines=("headline_count", "sum"))
        )
        st.dataframe(
            coverage,
            hide_index=True,
            width="stretch",
            column_config={
                "sector": "Sector",
                "average_tickers_with_news": st.column_config.NumberColumn("Average daily ticker coverage", format="%.2f"),
                "headlines": st.column_config.NumberColumn("Aligned headlines", format="%d"),
            },
        )
    st.markdown("### Research exhibits")
    left, right = st.columns([1.45, 1])
    with left:
        st.image(str(FIGURES_DIR / "sector_sentiment_index.png"), caption="FinVADER sector indices, shown as 21-trading-day averages.", width="stretch")
    with right:
        st.image(str(FIGURES_DIR / "sentiment_model_comparison.png"), caption="Headline coverage comparison: baseline VADER and FinVADER.", width="stretch")
        st.caption("The precomputed sector exhibit shows the aligned analytical index; the interactive chart above applies the one-trading-day decision lag used to avoid look-ahead.")


def future_financial_statement_template() -> pd.DataFrame:
    """Describe planned fields without inventing financial observations."""
    return pd.DataFrame(
        {
            "Planned field": ["Revenue", "Net income", "EPS", "Gross margin", "Operating cash flow"],
            "Current status": ["Not connected"] * 5,
            "Future source": ["Verified company filings or licensed fundamentals provider"] * 5,
        }
    )


def render_research(weights: pd.DataFrame) -> None:
    page_header("Future product prototype", "Company Research", "Preview a planned company-analysis workflow using only the project’s verified ticker universe and portfolio holdings.")
    st.warning("FUTURE PRODUCT PROTOTYPE — Live financial-statement and company-news integration is outside the current implementation. No invented company financial values are displayed.")
    equities = sorted(t for t in weights["ticker"].unique() if not str(t).endswith("-USD"))
    query = st.text_input("Search by ticker", placeholder="Try NVDA, WMT or JPM…").strip().upper()
    matches = [ticker for ticker in equities if query in ticker][:12] if query else equities
    if not matches:
        st.warning("No company in the current 50-stock universe matches that search.")
        return
    selected = st.selectbox("Company", matches)
    sector = TICKER_SECTOR.get(selected, "Sector unavailable")
    st.markdown(f"### {selected} · {sector}")
    latest_date = weights["rebalance_date"].max()
    existing_holdings = weights.loc[(weights["ticker"] == selected) & (weights["rebalance_date"] == latest_date), ["fund", "weight"]].copy()
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("#### Future financial-statement workspace")
        st.dataframe(future_financial_statement_template(), hide_index=True, width="stretch")
    with right:
        st.markdown("#### Current project evidence")
        existing_holdings["weight"] = existing_holdings["weight"].map(lambda value: f"{value:.2%}")
        st.dataframe(existing_holdings.rename(columns={"fund": "Fund", "weight": "Latest target weight"}), hide_index=True, width="stretch")
        st.caption(f"Verified from fund_weights.csv at the {latest_date:%d %b %Y} rebalance.")
    st.markdown("#### Analyst workspace")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="feature-card"><h3>Business quality</h3><p>Future integration: segment economics, revenue durability and competitive positioning.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="feature-card"><h3>Financial health</h3><p>Future integration: leverage, liquidity, cash conversion and capital allocation.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="feature-card"><h3>Valuation</h3><p>Future integration: comparable multiples, expectations and scenario analysis.</p></div>', unsafe_allow_html=True)


def render_learn() -> None:
    page_header("Investor academy", "Learn the Financial Language", "Short, practical definitions for reading a company’s operating performance.")
    lessons = {
        "Revenue": ("The total value of goods or services sold before expenses.", "Look for durable growth and whether it comes from volume, pricing or acquisitions."),
        "Net Income": ("Profit remaining after operating costs, interest and taxes.", "Compare it with revenue and cash flow; one-off gains can make accounting profit look stronger."),
        "EPS": ("Earnings per share: net income attributable to common shareholders divided by diluted shares.", "EPS can rise because profit grows or because the company repurchases shares."),
        "ROE": ("Return on equity: net income relative to shareholders’ equity.", "A high ROE can signal efficiency, but excessive debt or a small equity base can inflate it."),
        "Gross Margin": ("Gross profit divided by revenue after direct production or service costs.", "Stable or rising margins may indicate pricing power, product mix improvement or cost control."),
        "Operating Cash Flow": ("Cash generated by core operations before investing and financing activities.", "Compare it with net income to assess earnings quality and working-capital pressure."),
    }
    cols = st.columns(2)
    for index, (term, (definition, use)) in enumerate(lessons.items()):
        with cols[index % 2]:
            with st.expander(term, expanded=index < 2):
                st.write(definition)
                st.markdown(f"**Investor lens:** {use}")
    st.info("Learning principle: no single metric is decisive. Read profitability, growth, balance-sheet risk and cash generation together.")


def initialise_portfolio(funds: list[str]) -> None:
    if "paper_cash" not in st.session_state:
        st.session_state.paper_cash = STARTING_CAPITAL
    if "paper_holdings" not in st.session_state:
        st.session_state.paper_holdings = {fund: 0.0 for fund in funds}
    if "paper_trades" not in st.session_state:
        st.session_state.paper_trades = []


def render_paper_trading(returns: pd.DataFrame) -> None:
    page_header("Simulation studio", "Paper Trading", "Practise allocating virtual capital to the systematic funds without real-money risk.")
    funds = list(returns.columns)
    initialise_portfolio(funds)
    nav = (1.0 + returns).cumprod().iloc[-1]
    market_value = sum(st.session_state.paper_holdings[fund] * nav[fund] for fund in funds)
    total_value = st.session_state.paper_cash + market_value
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Starting capital", "$100,000")
    p2.metric("Available cash", f"${st.session_state.paper_cash:,.2f}")
    p3.metric("Invested value", f"${market_value:,.2f}")
    p4.metric("Portfolio value", f"${total_value:,.2f}", f"{(total_value / STARTING_CAPITAL - 1):.2%}")

    left, right = st.columns([1, 1.35])
    with left:
        st.markdown("#### Virtual order ticket")
        fund = st.selectbox("Fund", funds, key="trade_fund")
        side = st.radio("Side", ["Buy", "Sell"], horizontal=True)
        dollars = st.number_input("Order value (USD)", min_value=100.0, max_value=100_000.0, value=5_000.0, step=500.0)
        price = float(nav[fund])
        st.caption(f"Simulated NAV: ${price:.4f} per unit · no fees or slippage")
        if st.button("Place virtual order", type="primary", width="stretch"):
            units = dollars / price
            if side == "Buy" and dollars <= st.session_state.paper_cash:
                st.session_state.paper_cash -= dollars
                st.session_state.paper_holdings[fund] += units
                st.session_state.paper_trades.append({"Side": side, "Fund": fund, "Value": dollars, "Units": units})
                st.success("Virtual buy order completed.")
                st.rerun()
            elif side == "Sell" and units <= st.session_state.paper_holdings[fund]:
                st.session_state.paper_cash += dollars
                st.session_state.paper_holdings[fund] -= units
                st.session_state.paper_trades.append({"Side": side, "Fund": fund, "Value": dollars, "Units": units})
                st.success("Virtual sell order completed.")
                st.rerun()
            else:
                st.error("Order rejected: insufficient virtual cash or holdings.")
        if st.button("Reset simulation", width="stretch"):
            st.session_state.paper_cash = STARTING_CAPITAL
            st.session_state.paper_holdings = {name: 0.0 for name in funds}
            st.session_state.paper_trades = []
            st.rerun()

    with right:
        st.markdown("#### Current virtual holdings")
        portfolio = pd.DataFrame(
            [
                {
                    "Fund": fund,
                    "Units": st.session_state.paper_holdings[fund],
                    "NAV": nav[fund],
                    "Market value": st.session_state.paper_holdings[fund] * nav[fund],
                }
                for fund in funds
            ]
        )
        st.dataframe(
            portfolio,
            hide_index=True,
            width="stretch",
            column_config={
                "Units": st.column_config.NumberColumn(format="%.2f"),
                "NAV": st.column_config.NumberColumn(format="$%.4f"),
                "Market value": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.markdown("#### Recent activity")
        if st.session_state.paper_trades:
            st.dataframe(pd.DataFrame(st.session_state.paper_trades[::-1]), hide_index=True, width="stretch")
        else:
            st.caption("No virtual orders placed yet.")
    st.markdown('<p class="disclaimer">Simulation only. NAVs are derived from historical backtests and are not live market prices. Orders do not model transaction costs, taxes, spreads or liquidity.</p>', unsafe_allow_html=True)


def render_about() -> None:
    page_header("Our purpose", "About Horizon", "A student-built FinTech prototype designed to help users understand companies and evidence before investing.")
    a, b, c = st.columns(3)
    a.markdown('<div class="feature-card"><span class="pill">TARGET USERS</span><h3>Curious self-directed investors</h3><p>People who want to understand companies, financial concepts and portfolio evidence before making an allocation decision.</p></div>', unsafe_allow_html=True)
    b.markdown('<div class="feature-card"><span class="pill">INNOVATION</span><h3>Structured + unstructured data</h3><p>Monthly portfolio optimisation is combined with FinVADER financial-news signals under strict look-ahead controls.</p></div>', unsafe_allow_html=True)
    c.markdown('<div class="feature-card"><span class="pill">PRINCIPLE</span><h3>Transparency before prediction</h3><p>Methods, assumptions and negative results are visible so investors can judge limitations rather than see a black box.</p></div>', unsafe_allow_html=True)
    st.markdown("### Future roadmap")
    roadmap = pd.DataFrame(
        {
            "Time horizon": ["Next", "Later", "Long term"],
            "Product milestone": ["Verified company statements and valuation data", "Transaction costs, turnover and scenario stress tests", "Live paper prices, alerts and personalised suitability controls"],
            "Investor benefit": ["Research grounded in reported fundamentals", "More realistic strategy expectations", "A safer path from education to informed action"],
        }
    )
    st.dataframe(roadmap, hide_index=True, width="stretch")
    st.markdown("---")
    st.markdown('<p class="disclaimer">Horizon is an educational prototype developed for FINS5545. It does not provide personal financial advice, execute real trades, or guarantee future performance. Live financial statements, EDGAR integration and real-time company news are future plans, not current features.</p>', unsafe_allow_html=True)


returns, metrics, weights, sentiment = load_artifacts()

with st.sidebar:
    st.markdown("## ✦ HORIZON")
    st.caption("UNDERSTAND BEFORE YOU INVEST")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Home", "Funds", "Sentiment", "Research", "Learn", "About", "Paper Trading"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Out-of-sample analytics · 2021–2023")
    st.caption("Educational prototype only")

if page == "Home":
    render_home(returns, metrics, weights)
elif page == "Funds":
    render_funds(returns, metrics, weights)
elif page == "Sentiment":
    render_sentiment(sentiment)
elif page == "Research":
    render_research(weights)
elif page == "Learn":
    render_learn()
elif page == "About":
    render_about()
else:
    render_paper_trading(returns)
