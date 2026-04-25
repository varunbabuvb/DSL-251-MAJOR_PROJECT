import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from functools import reduce

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Market Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  THEME / CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0e1a;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0d1226 0%, #111827 100%);
    border-right: 1px solid #1e2d47;
}

[data-testid="stSidebar"] * {
    color: #c9d1e3 !important;
}

/* Main area */
.main .block-container {
    background-color: #0a0e1a;
    padding: 2rem 3rem;
}

/* Page title */
.page-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 3rem;
    letter-spacing: 4px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.page-subtitle {
    font-size: 0.9rem;
    color: #64748b;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}

.kpi-card {
    background: linear-gradient(135deg, #111827, #1a2540);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
}

.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
}

.kpi-label {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.4rem;
}

.kpi-value {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.8rem;
    letter-spacing: 2px;
    color: #38bdf8;
    line-height: 1;
}

.kpi-sub {
    font-size: 0.7rem;
    color: #94a3b8;
    margin-top: 0.3rem;
}

/* Plot cards */
.plot-card {
    background: #111827;
    border: 1px solid #1e2d47;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.plot-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.4rem;
    letter-spacing: 3px;
    color: #818cf8;
    margin-bottom: 0.3rem;
}

/* Insight box */
.insight-box {
    background: linear-gradient(135deg, #0f2744, #1a1f35);
    border-left: 3px solid #38bdf8;
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin-top: 1rem;
    font-size: 0.85rem;
    color: #cbd5e1;
    line-height: 1.6;
}

.insight-box strong {
    color: #38bdf8;
}

/* Toggle buttons */
.stButton > button {
    background: linear-gradient(135deg, #1e3a5f, #1a2540) !important;
    color: #38bdf8 !important;
    border: 1px solid #38bdf8 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    letter-spacing: 1px !important;
    padding: 0.5rem 1rem !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #38bdf8, #818cf8) !important;
    color: #0a0e1a !important;
    transform: translateY(-1px) !important;
}

/* Footer */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1rem;
    letter-spacing: 3px;
    color: #334155;
    border-top: 1px solid #1e2d47;
    margin-top: 3rem;
}

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: #111827 !important;
    border: 1px solid #1e3a5f !important;
    color: #e8eaf0 !important;
    border-radius: 8px !important;
}

/* Section divider */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #1e3a5f, transparent);
    margin: 2rem 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('main_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])

    total_returns    = pd.read_csv('total_returns.csv')
    volume_df        = pd.read_csv('volume_df.csv')
    yearly_volume    = pd.read_csv('yearly_volume.csv')
    avg_volatility   = pd.read_csv('avg_volatility.csv')
    risk_return      = pd.read_csv('risk_return.csv')
    sharpe           = pd.read_csv('sharpe.csv')
    crash_analysis   = pd.read_csv('crash_analysis.csv')
    pharma_compare   = pd.read_csv('pharma_compare.csv')
    recovery_df      = pd.read_csv('recovery_df.csv')
    period_returns   = pd.read_csv('period_returns.csv')
    volume_periods   = pd.read_csv('volume_periods.csv')
    volatile_vs_drop = pd.read_csv('volatile_vs_drop.csv')
    highest_volume   = pd.read_csv('highest_volume.csv')
    model_results    = pd.read_csv('model_results.csv')
    parallel_covid   = pd.read_csv('parallel_covid.csv')

    return (df, total_returns, volume_df, yearly_volume, avg_volatility,
            risk_return, sharpe, crash_analysis, pharma_compare,
            recovery_df, period_returns, volume_periods,
            volatile_vs_drop, highest_volume, model_results, parallel_covid)

(df, total_returns, volume_df, yearly_volume, avg_volatility,
 risk_return, sharpe, crash_analysis, pharma_compare,
 recovery_df, period_returns, volume_periods,
 volatile_vs_drop, highest_volume, model_results, parallel_covid) = load_data()

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#111827",
    plot_bgcolor="#111827",
    font=dict(family="DM Sans", color="#e8eaf0"),
    margin=dict(t=50, b=40, l=40, r=20),
)

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📈 STOCK MARKET ANALYSIS")
    st.markdown("---")
    page = st.selectbox("Navigate to", ["General Analysis", "COVID Analysis", "Model Prediction"])
    st.markdown("---")
    st.markdown("**Data Source:** Yahoo Finance (yfinance)")
    st.markdown("**Period:** 2016 – 2026")
    st.markdown("**Analysed :** 13 Stocks across 5 sectors")
    st.markdown("**Sectors:** IT · Banking · Pharma · FMCG · Aviation")

FOOTER = """
<div class="footer">
    DSL 251 &nbsp;|&nbsp; MAJOR PROJECT &nbsp;|&nbsp; STOCK MARKET ANALYSIS &nbsp;|&nbsp; DATA ANALYTICS AND VISUALISATION
</div>
"""

# ═══════════════════════════════════════════════════════════
#  PAGE 1 — GENERAL ANALYSIS
# ═══════════════════════════════════════════════════════════
if page == "General Analysis":

    st.markdown('<div class="page-title">GENERAL ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Overview · Returns · Risk · Volume · Volatility</div>', unsafe_allow_html=True)

    # KPI CARDS
    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Best Performing Stock</div>
            <div class="kpi-value">ICICI</div>
            <div class="kpi-sub">+425.82% return (2016–2026)</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Worst Performing Stock</div>
            <div class="kpi-value">ITC</div>
            <div class="kpi-sub">+95.82% return (2016–2026)</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Highest Sharpe Ratio</div>
            <div class="kpi-value">ICICI</div>
            <div class="kpi-sub">0.044 — Best risk-adjusted return</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Most Traded Stock</div>
            <div class="kpi-value">SBI</div>
            <div class="kpi-sub">24.2M avg daily volume</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 1: CLOSING PRICE ──────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">📊 CLOSING STOCK PRICE TREND</div>', unsafe_allow_html=True)
    with col2:
        show_p1 = st.button("Show / Hide ▾", key="p1")

    if 'show_p1' not in st.session_state:
        st.session_state.show_p1 = True
    if show_p1:
        st.session_state.show_p1 = not st.session_state.show_p1

    if st.session_state.show_p1:
        fig = px.line(df, x='Date', y='Close', color='Stock',
                      title='Closing Stock Price of Every Company (2016–2026)'
                    )
        fig.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 All 13 stocks show a general <strong>upward trend from 2016 to 2026</strong> with a sharp visible dip
        around <strong>March 2020</strong> during the COVID crash. Post-2021, all sectors recovered and reached
        new highs — confirming the Indian market's long-term resilience. Stocks like <strong>HDFC and Nestle</strong>
        trade at significantly higher absolute prices, while <strong>Wipro and Cipla</strong> remain in lower price bands.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 2: TOTAL RETURNS ──────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">💰 TOTAL RETURNS 2016–2026</div>', unsafe_allow_html=True)
    with col2:
        show_p2 = st.button("Show / Hide ▾", key="p2")

    if 'show_p2' not in st.session_state:
        st.session_state.show_p2 = True
    if show_p2:
        st.session_state.show_p2 = not st.session_state.show_p2

    if st.session_state.show_p2:
        tr = total_returns.sort_values('Total_Return', ascending=True)
        fig = px.bar(tr, x='Total_Return', y='Stock', orientation='h', color='Sector',
                     title='Total Returns Per Stock 2016–2026 (%)',
                     text=tr['Total_Return'].round(2))
        fig.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig, width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>ICICI Bank leads with +425.82%</strong> total return followed closely by
        <strong>Apollo at +425%</strong> — both nearly 4.5x returns in 10 years.
        <strong>ITC performs worst at just +95.82%</strong> despite being an FMCG giant,
        reflecting regulatory headwinds on its tobacco business. The <strong>Banking and Pharma</strong>
        sectors dominate the top performers while <strong>FMCG</strong> lags behind.
        An investor putting ₹1 lakh in ICICI in 2016 would have <strong>₹5.25 lakhs today</strong>.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 3: RISK VS RETURN ─────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">⚖️ RISK VS RETURN</div>', unsafe_allow_html=True)
    with col2:
        show_p3 = st.button("Show / Hide ▾", key="p3")

    if 'show_p3' not in st.session_state:
        st.session_state.show_p3 = True
    if show_p3:
        st.session_state.show_p3 = not st.session_state.show_p3

    if st.session_state.show_p3:
        fig = px.scatter(risk_return, x='Volatility', y='Avg_Return',
                         color='Sector', text='Stock', size='Volatility',
                         title='Risk vs Return — All Stocks',
                         labels={'Volatility': 'Risk (Std of Daily Return)',
                                 'Avg_Return': 'Average Daily Return %'}
                        )
        fig.update_layout(**PLOTLY_THEME)
        fig.update_traces(textposition='top center')
        fig.add_hline(y=0, line_dash='dash', line_color='#64748b', opacity=0.5)
        fig.add_vline(x=risk_return['Volatility'].mean(), line_dash='dash',
                      line_color='#f87171', opacity=0.5)
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>Pharma stocks</strong> sit in the ideal quadrant — above average return with below average risk.
        <strong>IndiGo (Aviation)</strong> carries high risk with poor returns, making it the worst
        risk-adjusted investment. <strong>FMCG stocks</strong> cluster near zero return with low risk —
        safe but not rewarding. The <strong>red vertical line</strong> separates high-risk from low-risk stocks;
        most Banking stocks fall on the riskier right side yet still deliver strong returns.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 4: SHARPE RATIO ───────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🏆 SHARPE RATIO BY STOCK</div>', unsafe_allow_html=True)
    with col2:
        show_p4 = st.button("Show / Hide ▾", key="p4")

    if 'show_p4' not in st.session_state:
        st.session_state.show_p4 = True
    if show_p4:
        st.session_state.show_p4 = not st.session_state.show_p4

    if st.session_state.show_p4:
        fig = px.bar(sharpe, x='Stock', y='Sharpe_Ratio', color='Sector',
                     title='Sharpe Ratio — Higher = Better Risk Adjusted Return',
                     text=sharpe['Sharpe_Ratio'].round(3))
        fig.update_layout(**PLOTLY_THEME)
        fig.add_hline(y=0, line_dash='dash', line_color='#64748b')
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>ICICI Bank tops the Sharpe Ratio at 0.044</strong>, followed by
        <strong>Apollo (0.043)</strong>, <strong>SBI (0.040)</strong> and <strong>HDFC (0.037)</strong>.
        All stocks above <strong>0.036</strong> are considered efficient investments relative to
        India's risk-free rate of <strong>6.5% annually</strong>.
        <strong>HUL at 0.036</strong> is the most efficient FMCG stock.
        Stocks below 0 would indicate returns worse than a fixed deposit — none of our stocks fall there.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 5: AVERAGE DAILY VOLUME ───────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">📦 AVERAGE DAILY VOLUME</div>', unsafe_allow_html=True)
    with col2:
        show_p5 = st.button("Show / Hide ▾", key="p5")

    if 'show_p5' not in st.session_state:
        st.session_state.show_p5 = True
    if show_p5:
        st.session_state.show_p5 = not st.session_state.show_p5

    if st.session_state.show_p5:
        fig = px.bar(volume_df, x='Stock', y='Volume', color='Sector',
                     title='Average Daily Volume Per Stock (2016–2026)',
                     text=round(volume_df['Volume'], 2))
        fig.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>SBI dominates with 24.24 million average daily shares traded</strong> —
        nearly <strong>40x more than Apollo</strong> which has the lowest volume at just <strong>604,949 shares/day</strong>.
        The entire <strong>Banking sector averages over 18M shares daily</strong> reflecting massive
        retail and institutional participation. <strong>IT sector averages 8–13M</strong> shares,
        while <strong>Pharma and Aviation remain below 5M</strong> — indicating lower liquidity
        and fewer active traders in those sectors.
        </div>
        """, unsafe_allow_html=True)

    # ── PLOT 6: VOLATILITY ─────────────────────
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🌊 AVERAGE VOLATILITY PER STOCK</div>', unsafe_allow_html=True)
    with col2:
        show_p6 = st.button("Show / Hide ▾", key="p6")

    if 'show_p6' not in st.session_state:
        st.session_state.show_p6 = True
    if show_p6:
        st.session_state.show_p6 = not st.session_state.show_p6

    if st.session_state.show_p6:
        fig = px.bar(avg_volatility, x='Stock', y='Volatility', color='Sector',
                     title='Average 30-Day Rolling Volatility Per Stock',
                     text=avg_volatility['Volatility'].round(2))
        fig.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>Banking sector leads in volatility</strong> with SBI and ICICI showing
        the highest 30-day rolling standard deviation — confirming Banking is the
        <strong>riskiest sector for short-term trading</strong>.
        <strong>FMCG stocks (HUL, ITC, Nestle) show the lowest volatility</strong>
        making them the safest defensive investments. <strong>Pharma sits in the middle</strong>
        — moderate risk with decent returns making it the most balanced sector overall.
        </div>
        """, unsafe_allow_html=True)

    st.markdown(FOOTER, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  PAGE 2 — COVID ANALYSIS
# ═══════════════════════════════════════════════════════════
elif page == "COVID Analysis":

    st.markdown('<div class="page-title">COVID-19 IMPACT ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Crash · Sector Comparison · Recovery · Volume · Correlation</div>', unsafe_allow_html=True)

    # KPI CARDS
    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Worst Hit Stock</div>
            <div class="kpi-value">ICICI</div>
            <div class="kpi-sub">-46% drop during COVID crash</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Most Resilient Stock</div>
            <div class="kpi-value">HUL</div>
            <div class="kpi-sub">Only -10.68% drop, recovered in 2 days</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Slowest Recovery</div>
            <div class="kpi-value">SBI</div>
            <div class="kpi-sub">Took 320 days to recover</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Pharma vs Banking</div>
            <div class="kpi-value">+3.66% vs -16.87%</div>
            <div class="kpi-sub">Sector performance during COVID</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 1: PRICE DROP BAR ─────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">📉 STOCK PRICE DROP DURING COVID CRASH</div>', unsafe_allow_html=True)
    with col2:
        show_c1 = st.button("Show / Hide ▾", key="c1")

    if 'show_c1' not in st.session_state:
        st.session_state.show_c1 = True
    if show_c1:
        st.session_state.show_c1 = not st.session_state.show_c1

    if st.session_state.show_c1:
        fig = px.bar(crash_analysis, x='Stock', y='Drop_Percentage', color='Sector',
                     title='Stock Price Drop During COVID Crash (%) by Sector',
                     text=crash_analysis['Drop_Percentage'].round(2))
        fig.update_layout(**PLOTLY_THEME)
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>ICICI Bank suffered the steepest drop at -46%</strong> during the COVID crash period
        (Jan–May 2020), followed by <strong>IndiGo at -39%</strong> — reflecting the complete shutdown
        of aviation. <strong>Cipla was the most resilient Pharma stock at only -16%</strong>,
        while <strong>HUL recorded the smallest overall drop at -10.68%</strong> — confirming
        that consumer staples are recession-proof. <strong>Banking sector averaged a -35% drop</strong>
        driven by fears of NPAs and economic contraction.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 2: PARALLEL COORDINATES ──────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🔀 STOCK PRICE JOURNEY THROUGH COVID EVENTS</div>', unsafe_allow_html=True)
    with col2:
        show_c2 = st.button("Show / Hide ▾", key="c2")

    if 'show_c2' not in st.session_state:
        st.session_state.show_c2 = True
    if show_c2:
        st.session_state.show_c2 = not st.session_state.show_c2

    if st.session_state.show_c2:
        sector_encoding = {'IT': 0, 'Banking': 1, 'Pharma': 2, 'FMCG': 3, 'Aviation': 4}
        parallel_covid['Sector_Code'] = parallel_covid['Sector'].map(sector_encoding)
        fig = px.parallel_coordinates(parallel_covid,
                                      color='Sector_Code',
                                      dimensions=['Pre_COVID', 'Pandemic_Declared', 'Lockdown',
                                                  'Lockdown_Extended', 'Lockdown_End'],
                                      title='Price Journey: 0=IT · 1=Banking · 2=Pharma · 3=FMCG · 4=Aviation',
                                      color_continuous_scale=['#38bdf8', '#818cf8', '#34d399',
                                                              '#fb923c', '#f87171']
                                      )
        fig.update_layout(**PLOTLY_THEME)
        fig.update_layout(height=500)
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 The parallel coordinates plot reveals the <strong>price journey of every stock</strong>
        across 5 key COVID milestones. <strong>Banking lines (purple) show the steepest downward slope</strong>
        from Pre-COVID to Lockdown. <strong>FMCG lines (orange) remain relatively flat</strong> throughout —
        confirming stability. <strong>Pharma lines (green) show the least deviation</strong>
        across all milestones. IT stocks recovered sharply during Lockdown End showing
        <strong>digital demand benefited them</strong> during the work-from-home era.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 3: DID PHARMA RISE ────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">💊 DID PHARMA RISE DURING COVID?</div>', unsafe_allow_html=True)
    with col2:
        show_c3 = st.button("Show / Hide ▾", key="c3")

    if 'show_c3' not in st.session_state:
        st.session_state.show_c3 = True
    if show_c3:
        st.session_state.show_c3 = not st.session_state.show_c3

    if st.session_state.show_c3:
        colors = ['#34d399' if x > 0 else '#f87171' for x in pharma_compare['Change_%']]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=pharma_compare['Sector'], y=pharma_compare['Change_%'],
            marker_color=colors,
            text=pharma_compare['Change_%'].round(2),
            textposition='outside'
        ))
        fig.add_hline(y=0, line_dash='dash', line_color='#64748b')
        fig.update_layout(title='Sector Performance During COVID vs Pre-COVID (%)',
                          **PLOTLY_THEME)
        st.plotly_chart(fig,width='stretch')
        st.markdown("""
        <div class="insight-box">
        📌 <strong>Pharma sector rose +3.66% during COVID</strong> compared to the 3 months before it —
        directly confirming the hypothesis. <strong>Banking fell the hardest at -16.87%</strong>
        as economic uncertainty froze lending activity. <strong>Aviation barely stayed positive</strong>
        in early COVID as stocks hadn't fully crashed yet. This chart proves
        <strong>sector rotation happened in real-time</strong> — investors moved money from
        Banking to Pharma during the pandemic.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 4: RECOVERY DAYS ─────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">⏱️ DAYS TO RECOVER TO PRE-COVID PRICE</div>', unsafe_allow_html=True)
    with col2:
        show_c4 = st.button("Show / Hide ▾", key="c4")

    if 'show_c4' not in st.session_state:
        st.session_state.show_c4 = True
    if show_c4:
        st.session_state.show_c4 = not st.session_state.show_c4

    if st.session_state.show_c4:
        rec = recovery_df.dropna(subset=['Days_To_Recover']).sort_values('Days_To_Recover')
        fig, ax = plt.subplots(figsize=(12, 6))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        sector_colors = {'IT': '#38bdf8', 'Banking': '#818cf8',
                         'Pharma': '#34d399', 'FMCG': '#fb923c', 'Aviation': '#f87171'}
        for _, row in rec.iterrows():
            color = sector_colors.get(row['Sector'], '#94a3b8')
            ax.barh(row['Stock'], row['Days_To_Recover'], color=color, alpha=0.85)
            ax.text(row['Days_To_Recover'] + 3, row['Stock'],
                    f"{int(row['Days_To_Recover'])} days", va='center',
                    color='#e8eaf0', fontsize=9)
        ax.set_xlabel('Days After Crash (March 23, 2020)', color='#94a3b8')
        ax.set_title('Days for Each Stock to Recover to Pre-COVID Price', color='#e8eaf0')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e2d47')
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=c, label=s) for s, c in sector_colors.items()]
        ax.legend(handles=legend_elements, facecolor='#111827', labelcolor='#e8eaf0')
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 <strong>HUL recovered in just 2 days</strong> — the fastest recovery of all 13 stocks,
        reflecting the defensive nature of consumer staples. <strong>ITC took 318 days</strong> and
        <strong>SBI took 320 days</strong> — both nearly a full year to return to pre-COVID levels.
        <strong>Pharma stocks recovered within 30–60 days</strong> on average, while
        <strong>IT stocks recovered within 90–120 days</strong> driven by WFH demand.
        The recovery timeline directly maps to how severely each sector was economically impacted.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 5: DAILY RETURNS SPLIT ────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">📊 DAILY RETURNS ACROSS COVID PERIODS</div>', unsafe_allow_html=True)
    with col2:
        show_c5 = st.button("Show / Hide ▾", key="c5")

    if 'show_c5' not in st.session_state:
        st.session_state.show_c5 = True
    if show_c5:
        st.session_state.show_c5 = not st.session_state.show_c5

    if st.session_state.show_c5:
        period_order = ['Pre COVID', 'First Case', 'Pandemic Declared', 'Lockdown',
                        'Lockdown Extended', 'Unlock', 'Vaccination',
                        'Second Wave', 'Second Wave End', 'Third Wave', 'Post COVID']
        period_returns['Period'] = pd.Categorical(
            period_returns['Period'], categories=period_order, ordered=True)
        period_returns_s = period_returns.sort_values('Period')

        covid_periods = ['Pre COVID', 'First Case', 'Pandemic Declared',
                         'Lockdown', 'Lockdown Extended', 'Unlock']
        post_periods = ['Unlock', 'Vaccination', 'Second Wave',
                        'Second Wave End', 'Third Wave', 'Post COVID']

        covid_data = period_returns_s[period_returns_s['Period'].isin(covid_periods)]
        post_data  = period_returns_s[period_returns_s['Period'].isin(post_periods)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
        for ax in [ax1, ax2]:
            ax.set_facecolor('#111827')
            fig.patch.set_facecolor('#111827')

        sns.lineplot(data=covid_data, x='Period', y='Daily_Return',
                     hue='Sector', marker='o', ax=ax1,
                     palette=['#38bdf8', '#818cf8', '#34d399', '#fb923c', '#f87171'])
        ax1.axhline(y=0, color='#64748b', linestyle='--', alpha=0.5)
        ax1.set_title('COVID Crash Period', color='#e8eaf0')
        ax1.tick_params(axis='x', rotation=45, colors='#94a3b8')
        ax1.tick_params(axis='y', colors='#94a3b8')
        ax1.set_xlabel('', color='#94a3b8')
        ax1.legend(facecolor='#111827', labelcolor='#e8eaf0', fontsize=8)

        sns.lineplot(data=post_data, x='Period', y='Daily_Return',
                     hue='Sector', marker='o', ax=ax2,
                     palette=['#38bdf8', '#818cf8', '#34d399', '#fb923c', '#f87171'])
        ax2.axhline(y=0, color='#64748b', linestyle='--', alpha=0.5)
        ax2.set_title('Recovery and Post COVID Period', color='#e8eaf0')
        ax2.tick_params(axis='x', rotation=45, colors='#94a3b8')
        ax2.tick_params(axis='y', colors='#94a3b8')
        ax2.set_xlabel('', color='#94a3b8')
        ax2.legend(facecolor='#111827', labelcolor='#e8eaf0', fontsize=8)

        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 The sharpest negative returns occurred during <strong>Pandemic Declared (March 12, 2020)</strong>
        — Banking dropped nearly <strong>-4% average daily return</strong> in that period.
        <strong>Pharma spiked to +2.7% average daily return during Lockdown</strong> — the highest
        of any sector in any period. Post-Vaccination, all sectors stabilised around 0%–0.3%
        daily returns confirming <strong>market normalisation by mid-2021</strong>.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 6: VOLATILITY OVER TIME ───────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🌊 VOLATILITY OVER TIME WITH COVID MARKERS</div>', unsafe_allow_html=True)
    with col2:
        show_c6 = st.button("Show / Hide ▾", key="c6")

    if 'show_c6' not in st.session_state:
        st.session_state.show_c6 = True
    if show_c6:
        st.session_state.show_c6 = not st.session_state.show_c6

    if st.session_state.show_c6:
        covid_start = pd.to_datetime('2020-03-25')
        covid_end   = pd.to_datetime('2021-01-16')
        sectors = ['Pharma', 'IT', 'Banking', 'FMCG', 'Aviation']
        pal = ['#34d399', '#38bdf8', '#818cf8', '#fb923c', '#f87171']

        fig, ax = plt.subplots(figsize=(14, 6))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')

        for sector, color in zip(sectors, pal):
            d = df[df['Sector'] == sector]
            ax.plot(d['Date'], d['Volatility'], label=sector, color=color, alpha=0.8)

        ax.axvline(covid_start, color='#f87171', linestyle='--', linewidth=1.5, label='COVID Start')
        ax.axvline(covid_end,   color='#34d399', linestyle='--', linewidth=1.5, label='COVID End')
        ax.set_title('Overall Volatility by Sector (2016–2026)', color='#e8eaf0')
        ax.tick_params(colors='#94a3b8')
        ax.legend(facecolor='#111827', labelcolor='#e8eaf0')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e2d47')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 <strong>Banking sector peaked at nearly 7 on the volatility scale</strong> during the COVID crash —
        the highest of all sectors. All sectors show a <strong>sharp volatility spike between the two red markers</strong>
        (COVID start and end). Post-vaccination (after January 2021), volatility for all sectors
        <strong>dropped back below 2</strong> — confirming market stabilisation.
        <strong>FMCG maintained the lowest volatility throughout</strong> the entire 10-year period.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 7: VOLUME ACROSS COVID PERIODS ────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">📦 VOLUME ACROSS ALL COVID PERIODS</div>', unsafe_allow_html=True)
    with col2:
        show_c7 = st.button("Show / Hide ▾", key="c7")

    if 'show_c7' not in st.session_state:
        st.session_state.show_c7 = True
    if show_c7:
        st.session_state.show_c7 = not st.session_state.show_c7

    if st.session_state.show_c7:
        period_order = ['Pre COVID', 'First Case', 'Pandemic Declared', 'Lockdown',
                        'Lockdown Extended', 'Unlock', 'Vaccination',
                        'Second Wave', 'Second Wave End', 'Third Wave', 'Post COVID']
        volume_periods['Period'] = pd.Categorical(
            volume_periods['Period'], categories=period_order, ordered=True)
        vp = volume_periods.sort_values('Period')

        fig, ax = plt.subplots(figsize=(14, 6))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        pal = {'IT': '#38bdf8', 'Banking': '#818cf8', 'Pharma': '#34d399',
               'FMCG': '#fb923c', 'Aviation': '#f87171'}
        sns.lineplot(data=vp, x='Period', y='Volume', hue='Sector',
                     marker='o', linewidth=2.5, ax=ax, palette=pal)
        ax.set_title('Average Trading Volume by Sector Across COVID Periods', color='#e8eaf0')
        ax.tick_params(axis='x', rotation=45, colors='#94a3b8')
        ax.tick_params(axis='y', colors='#94a3b8')
        ax.legend(facecolor='#111827', labelcolor='#e8eaf0')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e2d47')
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 <strong>Volume spiked most during the Pandemic Declared period</strong> across all sectors —
        confirming mass panic selling and buying when WHO declared COVID a pandemic on March 12, 2020.
        <strong>Banking sector volume remained consistently highest</strong> across all periods.
        Interestingly, <strong>post-COVID volume is higher than pre-COVID</strong> across all sectors —
        suggesting the pandemic brought <strong>new retail investors into the market</strong>
        who continued trading after restrictions ended.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 8: CORRELATION HEATMAP ────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🔗 CORRELATION: NORMAL VS COVID</div>', unsafe_allow_html=True)
    with col2:
        show_c8 = st.button("Show / Hide ▾", key="c8")

    if 'show_c8' not in st.session_state:
        st.session_state.show_c8 = True
    if show_c8:
        st.session_state.show_c8 = not st.session_state.show_c8

    if st.session_state.show_c8:
        normal = df[df['Date'] < '2020-01-30']
        crash  = df[(df['Date'] >= '2020-03-12') & (df['Date'] <= '2020-05-03')]

        normal_corr = normal.pivot_table(index='Date', columns='Stock',
                                         values='Daily_Return').corr()
        crash_corr  = crash.pivot_table(index='Date', columns='Stock',
                                        values='Daily_Return').corr()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        for ax in [ax1, ax2]:
            ax.set_facecolor('#111827')
        fig.patch.set_facecolor('#111827')

        sns.heatmap(normal_corr, annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax1, linewidths=0.3)
        ax1.set_title('Normal Times Correlation (Pre-COVID)', color='#e8eaf0')

        sns.heatmap(crash_corr, annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax2, linewidths=0.3)
        ax2.set_title('During COVID Crash Correlation', color='#e8eaf0')

        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 During normal times, average cross-stock correlation was <strong>0.211</strong> — most stocks
        moved independently. During the COVID crash, this jumped to <strong>0.56</strong> —
        a <strong>165% increase in correlation</strong>. This means stocks that were independent
        suddenly moved together as <strong>panic selling affected all sectors simultaneously</strong>
        regardless of individual fundamentals. This is a classic market crisis signature
        confirming COVID caused a <strong>systemic shock, not a sector-specific one</strong>.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 9: VOLATILE VS DROP ───────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">💥 PRE-COVID VOLATILITY VS COVID DROP</div>', unsafe_allow_html=True)
    with col2:
        show_c9 = st.button("Show / Hide ▾", key="c9")

    if 'show_c9' not in st.session_state:
        st.session_state.show_c9 = True
    if show_c9:
        st.session_state.show_c9 = not st.session_state.show_c9

    if st.session_state.show_c9:
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        pal = {'IT': '#38bdf8', 'Banking': '#818cf8', 'Pharma': '#34d399',
               'FMCG': '#fb923c', 'Aviation': '#f87171'}
        sns.scatterplot(data=volatile_vs_drop, x='Pre_Volatility', y='Drop_Percentage',
                        hue='Sector', s=200, ax=ax, palette=pal)
        for _, row in volatile_vs_drop.iterrows():
            ax.text(row['Pre_Volatility'] + 0.02, row['Drop_Percentage'],
                    row['Stock'], fontsize=9, color='#e8eaf0')
        ax.axhline(y=0, color='#64748b', linestyle='--', alpha=0.5)
        ax.set_title('Pre-COVID Volatility vs Drop During COVID Crash', color='#e8eaf0')
        ax.tick_params(colors='#94a3b8')
        ax.legend(facecolor='#111827', labelcolor='#e8eaf0')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e2d47')
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 <strong>HUL had low pre-COVID volatility yet showed a relatively high drop</strong> —
        suggesting even stable stocks were not immune to panic selling.
        <strong>ICICI and SBI had high pre-COVID volatility yet dropped less than expected</strong>
        — possibly due to government and RBI intervention protecting banking stocks.
        This disproves the assumption that <strong>more volatile stocks always crash harder</strong>
        — during COVID, sector identity mattered more than individual stock volatility history.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 10: HIGHEST SINGLE DAY VOLUME ─────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🚀 HIGHEST SINGLE DAY VOLUME DURING COVID</div>', unsafe_allow_html=True)
    with col2:
        show_c10 = st.button("Show / Hide ▾", key="c10")

    if 'show_c10' not in st.session_state:
        st.session_state.show_c10 = True
    if show_c10:
        st.session_state.show_c10 = not st.session_state.show_c10

    if st.session_state.show_c10:
        fig = px.bar(highest_volume, x='Stock', y='Volume', color='Sector',
                     title='Highest Single Day Volume Per Stock During COVID Period',
                     text=highest_volume['Volume'].apply(lambda x: f'{x/1e6:.2f}M')
                    )
        fig.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("""
        <div class="insight-box">
        📌 <strong>Wipro recorded the highest single day volume during COVID at 260.74 million shares</strong>
        — an extraordinary spike likely driven by a major corporate announcement or index rebalancing.
        <strong>Banking stocks (SBI, HDFC, ICICI) all appear in the top volume days</strong>
        reflecting the extreme panic activity in the most liquid sector.
        High single-day volume combined with sharp price drops on those same days confirms
        <strong>panic selling was the dominant behaviour during peak COVID uncertainty</strong>.
        </div>
        """, unsafe_allow_html=True)

    st.markdown(FOOTER, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  PAGE 3 — MODEL PREDICTION
# ═══════════════════════════════════════════════════════════
elif page == "Model Prediction":

    st.markdown('<div class="page-title">MODEL PREDICTION</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Linear Regression · Feature Engineering · TCS 2026 Forecast</div>', unsafe_allow_html=True)

    # KPI CARDS
    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">R² Score</div>
            <div class="kpi-value">0.998</div>
            <div class="kpi-sub">99.8% variance explained</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Mean Absolute Error</div>
            <div class="kpi-value">₹8.49</div>
            <div class="kpi-sub">Avg prediction error per day</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Mean Squared Error</div>
            <div class="kpi-value">196.59</div>
            <div class="kpi-sub">Penalises large errors</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Test Period</div>
            <div class="kpi-value">JAN–APR 2026</div>
            <div class="kpi-sub">~90 days of prediction</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 1: ACTUAL VS PREDICTED ────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">📈 ACTUAL VS PREDICTED — TCS 2026</div>', unsafe_allow_html=True)
    with col2:
        show_m1 = st.button("Show / Hide ▾", key="m1")

    if 'show_m1' not in st.session_state:
        st.session_state.show_m1 = True
    if show_m1:
        st.session_state.show_m1 = not st.session_state.show_m1

    if st.session_state.show_m1:
        model_results['Date'] = pd.to_datetime(model_results['Date'])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=model_results['Date'], y=model_results['Actual'],
                                 name='Actual Price', line=dict(color='#38bdf8', width=2)))
        fig.add_trace(go.Scatter(x=model_results['Date'], y=model_results['Predicted'],
                                 name='Predicted Price',
                                 line=dict(color='#f87171', width=2, dash='dash')))
        fig.update_layout(title='TCS Stock Price — Actual vs Predicted (2026)',
                          xaxis_title='Date', yaxis_title='Close Price (₹)',
                          **PLOTLY_THEME)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("""
        <div class="insight-box">
        📌 The predicted line <strong>closely follows the actual TCS price trajectory throughout Jan–Apr 2026</strong>
        including the sharp decline from <strong>₹3,200 in January to ₹2,350 by April</strong>.
        With an <strong>R² of 0.998</strong>, the model explains <strong>99.8% of price variance</strong>.
        The <strong>average prediction error is just ₹8.49 per day</strong> — remarkably low given
        TCS traded between ₹2,350 and ₹3,200 during this period (an error rate of less than 0.3%).
        The model struggled slightly during <strong>sudden sharp drops in February 2026</strong>
        which is expected as linear models cannot anticipate sudden external shocks.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── PLOT 2: RESIDUAL PLOT ──────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🔍 RESIDUAL ANALYSIS</div>', unsafe_allow_html=True)
    with col2:
        show_m2 = st.button("Show / Hide ▾", key="m2")

    if 'show_m2' not in st.session_state:
        st.session_state.show_m2 = True
    if show_m2:
        st.session_state.show_m2 = not st.session_state.show_m2

    if st.session_state.show_m2:
        residuals = model_results['Actual'] - model_results['Predicted']
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        ax.scatter(model_results['Actual'], residuals, color='#818cf8', alpha=0.6, s=40)
        ax.axhline(y=0, color='#f87171', linestyle='--', linewidth=1.5)
        ax.set_title('Residual Plot — Actual Price vs Residuals', color='#e8eaf0')
        ax.set_xlabel('Actual Price (₹)', color='#94a3b8')
        ax.set_ylabel('Residuals', color='#94a3b8')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e2d47')
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        <div class="insight-box">
        📌 Residuals are <strong>mostly scattered around zero</strong> with no clear systematic pattern —
        this is the ideal behaviour for a well-fitted regression model.
        A few <strong>outlier residuals appear during periods of sharp price drops</strong>
        (visible as points far from the zero line) — confirming the model handles
        gradual trends well but <strong>slightly underestimates sudden market movements</strong>.
        The overall random scatter confirms <strong>no significant bias</strong> in the model's predictions.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── MODEL INFO ─────────────────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="plot-title">🤖 MODEL DETAILS & FEATURES USED</div>', unsafe_allow_html=True)
    with col2:
        show_m3 = st.button("Show / Hide ▾", key="m3")

    if 'show_m3' not in st.session_state:
        st.session_state.show_m3 = True
    if show_m3:
        st.session_state.show_m3 = not st.session_state.show_m3

    if st.session_state.show_m3:
        st.markdown("""
        <div class="insight-box">
        <strong>Model:</strong> Multivariate Linear Regression (sklearn)<br><br>
        <strong>Target Variable:</strong> TCS Closing Price (₹)<br><br>
        <strong>Features Used:</strong><br>
        &nbsp;&nbsp;• <strong>MA7</strong> — 7-day moving average (short-term trend)<br>
        &nbsp;&nbsp;• <strong>MA30</strong> — 30-day moving average (long-term trend)<br>
        &nbsp;&nbsp;• <strong>Lag1</strong> — Yesterday's closing price (most recent signal)<br>
        &nbsp;&nbsp;• <strong>Lag7</strong> — Price from 7 days ago (weekly pattern)<br>
        &nbsp;&nbsp;• <strong>Daily Return</strong> — Momentum indicator<br>
        &nbsp;&nbsp;• <strong>Volatility</strong> — 7-day rolling standard deviation of returns<br><br>
        <strong>Train Period:</strong> January 2016 – December 2025 (~2,470 trading days)<br>
        <strong>Test Period:</strong> January 2026 – April 2026 (~90 trading days)<br><br>
        <strong>Why not random split?</strong> Stock prices are time-dependent — using random split
        would leak future data into training, giving artificially inflated accuracy.
        Chronological split ensures the model is tested on truly unseen future data.
        </div>
        """, unsafe_allow_html=True)

    st.markdown(FOOTER, unsafe_allow_html=True)
