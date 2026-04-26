from __future__ import annotations

import html
from typing import Any

import streamlit as st


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def safe_multiline_html(value: Any) -> str:
    return _esc(value).replace("\n", "<br/>")


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* ─── Background ─────────────────────────────────────────── */
.stApp { background: linear-gradient(135deg, #0A0E1A 0%, #0D1526 50%, #0A0E1A 100%) !important; }

/* ─── Sidebar ────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: rgba(17, 24, 39, 0.95) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
    backdrop-filter: blur(20px) !important;
}
[data-testid="stSidebar"] .stRadio label {
    padding: 8px 12px !important;
    border-radius: 8px !important;
    transition: background 0.2s !important;
    cursor: pointer !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(99,102,241,0.15) !important;
}

/* ─── Glass Cards ─────────────────────────────────────────── */
.glass-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px;
    padding: 20px 24px;
    margin: 10px 0;
    backdrop-filter: blur(12px);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(99,102,241,0.18);
    border-color: rgba(99,102,241,0.5);
}

/* ─── Supplier Card ───────────────────────────────────────── */
.supplier-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 14px;
    padding: 18px 22px;
    margin: 8px 0;
    position: relative;
    transition: all 0.2s ease;
}
.supplier-card:hover {
    border-color: rgba(99,102,241,0.5);
    box-shadow: 0 8px 32px rgba(99,102,241,0.15);
    transform: translateY(-1px);
}
.supplier-rank {
    font-size: 1.6rem;
    line-height: 1;
    margin-bottom: 4px;
}
.supplier-inn {
    font-size: 1.1rem;
    font-weight: 600;
    color: #E2E8F0;
    letter-spacing: 0.02em;
}
.supplier-meta {
    font-size: 0.82rem;
    color: #94A3B8;
    margin-top: 4px;
}
.score-bar-wrap { margin: 12px 0 4px; }
.score-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
}
.score-bar-fill {
    height: 8px;
    border-radius: 6px;
    background: linear-gradient(90deg, #6366F1, #8B5CF6, #10B981);
    transition: width 0.6s ease;
}
.score-label {
    font-size: 0.78rem;
    color: #94A3B8;
    margin-top: 4px;
}

/* ─── Strategy Cards ──────────────────────────────────────── */
.strategy-card {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    transition: all 0.2s;
}
.strategy-card:hover {
    background: rgba(99,102,241,0.14);
    box-shadow: 0 8px 28px rgba(99,102,241,0.2);
}
.strategy-share {
    font-size: 2.2rem;
    font-weight: 700;
    color: #6366F1;
    line-height: 1;
}
.strategy-inn {
    font-size: 0.9rem;
    color: #94A3B8;
    margin: 6px 0;
}

/* ─── Neighbor Cards ──────────────────────────────────────── */
.neighbor-card {
    background: rgba(16,185,129,0.07);
    border: 1px solid rgba(16,185,129,0.2);
    border-radius: 12px;
    padding: 14px 18px;
    margin: 6px 0;
}

/* ─── Section Headers ─────────────────────────────────────── */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: #E2E8F0;
    margin: 8px 0 4px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-sub {
    font-size: 0.92rem;
    color: #64748B;
    margin-bottom: 20px;
}

/* ─── Stat Pills ──────────────────────────────────────────── */
.stat-pill {
    display: inline-block;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.82rem;
    color: #A5B4FC;
    margin: 3px;
}

/* ─── Metric Blocks ───────────────────────────────────────── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    min-height: 124px !important;
    overflow: visible !important;
}
[data-testid="stMetricLabel"] {
    min-height: 2.15rem !important;
    line-height: 1.15 !important;
    white-space: normal !important;
}
[data-testid="stMetricValue"] {
    color: #6366F1 !important;
    font-weight: 700 !important;
    font-size: clamp(1.45rem, 0.95rem + 1.05vw, 2.35rem) !important;
    line-height: 1.08 !important;
    max-width: 100% !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
[data-testid="stMetricValue"] > div {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    overflow-wrap: normal !important;
    word-break: normal !important;
}
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"],
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: normal !important;
    overflow-wrap: normal !important;
    word-break: normal !important;
    margin: 0 !important;
}

.hero-metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px;
    padding: 14px 18px;
    min-height: 132px;
}
.hero-metric-label {
    color: rgba(250,250,250,0.85);
    font-size: 0.95rem;
    line-height: 1.2;
    margin-bottom: 14px;
}
.hero-metric-value {
    color: #6366F1;
    font-weight: 700;
    font-size: clamp(1.5rem, 1.2rem + 0.9vw, 2.2rem);
    line-height: 1.1;
    white-space: normal;
    overflow-wrap: anywhere;
}

/* ─── Buttons ─────────────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1, #8B5CF6) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.5) !important;
}

/* ─── Input Fields ────────────────────────────────────────── */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important;
    color: #E2E8F0 !important;
}
.stSelectbox > div > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important;
}

/* ─── Divider ─────────────────────────────────────────────── */
hr { border-color: rgba(99,102,241,0.15) !important; }

/* ─── Info / Success boxes ────────────────────────────────── */
.stAlert { border-radius: 12px !important; }

/* ─── Dataframe ───────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 12px !important; overflow: hidden !important; }

/* ─── Spinner ─────────────────────────────────────────────── */
.stSpinner > div { border-top-color: #6366F1 !important; }

/* ─── Hide default streamlit footer ──────────────────────── */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


RANKS = ["1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10."]


def rank_icon(i: int) -> str:
    return RANKS[i] if i < len(RANKS) else f"#{i+1}"


def supplier_card(rank: int, inn: str, score: float, score_label: str, meta: str = "") -> str:
    pct = int(score * 100)
    bar_color = (
        "#10B981" if score > 0.7 else
        "#6366F1" if score > 0.4 else
        "#F59E0B"
    )
    meta_block = f'<div class="supplier-meta">{_esc(meta)}</div>' if meta else ""
    return f"""
<div class="supplier-card">
  <div class="supplier-rank">{rank_icon(rank)}</div>
  <div class="supplier-inn">Tax ID {_esc(inn)}</div>
  {meta_block}
  <div class="score-bar-wrap">
    <div class="score-bar-bg">
      <div class="score-bar-fill" style="width:{pct}%;background:linear-gradient(90deg,{bar_color},{bar_color}99);"></div>
    </div>
    <div class="score-label">{_esc(score_label)}: {score:.3f}</div>
  </div>
</div>"""


def strategy_card(rank: int, inn: str, share_pct: float, quality_tier: str, logistics: float, region: str) -> str:
    return f"""
<div class="strategy-card">
  <div class="supplier-rank">{rank_icon(rank - 1)}</div>
  <div class="strategy-share">{share_pct}%</div>
  <div class="strategy-inn">Tax ID {_esc(inn)}</div>
  <div class="supplier-meta">{_esc(quality_tier)}</div>
  <div class="supplier-meta">Region {_esc(region)} &nbsp;|&nbsp; Logistics {logistics:.0%}</div>
</div>"""


def neighbor_card(inn: str, similarity: float, shared: int) -> str:
    pct = int(similarity * 100)
    return f"""
<div class="neighbor-card">
  <b>Tax ID {_esc(inn)}</b>
  <span class="stat-pill">similarity {pct}%</span>
  <span class="stat-pill">shared suppliers: {int(shared)}</span>
  <div class="score-bar-bg" style="margin-top:8px;">
    <div class="score-bar-fill" style="width:{pct}%;background:linear-gradient(90deg,#10B981,#6366F1);"></div>
  </div>
</div>"""


def section_header(icon: str, title: str, subtitle: str = ""):
    sub = f'<div class="section-sub">{_esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">{_esc(icon)} {_esc(title)}</div>{sub}',
        unsafe_allow_html=True,
    )


def glass_card(content: str, *, trusted_html: bool = False):
    body = content if trusted_html else _esc(content)
    st.markdown(f'<div class="glass-card">{body}</div>', unsafe_allow_html=True)


def stat_pills(*pills: str):
    chips = "".join(f'<span class="stat-pill">{_esc(p)}</span>' for p in pills)
    st.markdown(chips, unsafe_allow_html=True)
