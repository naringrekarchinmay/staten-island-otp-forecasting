"""Dispatch design system in MTA colors: fonts, global CSS, and shared page chrome.

MTA_BLUE is only for filled surfaces with white text (bullets, hover labels): it is
too dark for thin lines on the dark background, so lines and borders use SKY.
"""
import streamlit as st

MTA_BLUE = "#0039a6"   # MTA brand blue: filled badges/surfaces only
SKY = "#4f8fe0"        # lighter MTA blue: lines, borders, nav pill
YELLOW = "#fccc0a"     # MTA N/Q/R/W yellow: hero series and highlighted KPI
PURPLE = "#b933ad"     # 7-line purple: tertiary series
NAVY = "#1b2d52"
BG = "#0c1824"
BG_CARD = "#0a1520"
GREEN = "#22c55e"
RED = "#ef4444"
AMBER = "#f59e0b"
MUTED = "#2e5a6e"


def rgba(hex_color, alpha):
    """'#rrggbb' + alpha -> 'rgba(r,g,b,a)' for Plotly fills and CSS."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

def inject_styles():
    st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap');
.stApp { background-color: #0c1824; }
[data-testid="stSidebar"] { background-color: #0e1f30; border-right: 1px solid rgba(255,255,255,0.05); }
.block-container { padding-top: 4rem; padding-bottom: 2rem; max-width: 1240px; }
div[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { font-family: 'Barlow Condensed', sans-serif !important; text-transform: uppercase; letter-spacing: 0.04em; }
p, li, span, div { font-family: 'Barlow', sans-serif; }

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-top: 3px solid #4f8fe0;
    border-radius: 8px;
    padding: 14px 16px;
}
[data-testid="stMetric"] label p {
    font-family: 'DM Mono', monospace !important;
    font-size: 9.5px !important;
    color: #4a7a90 !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
}
[data-testid="stMetricValue"] {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-weight: 800;
    font-size: 42px !important;
    color: #ffffff;
    line-height: 1.05;
}
[data-testid="stMetricDelta"] { font-family: 'Barlow', sans-serif !important; font-size: 12px !important; }
div[class*="st-key-hero"] [data-testid="stMetricValue"] { color: #fccc0a !important; }
div[class*="st-key-hero"] [data-testid="stMetric"] { border-top-color: #fccc0a; }

/* Sidebar page links */
[data-testid="stSidebar"] [data-testid="stPageLink"] a,
[data-testid="stSidebar"] [data-testid="stPageLink"] a p {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-weight: 700 !important;
    font-size: 15.5px !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #4a7a90;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a { border-radius: 6px; padding: 2px 10px; }
/* Active page pill is injected per page in streamlit_app.py (keyed link containers) */

/* Breadcrumb page links (top bar) */
.crumbrow [data-testid="stPageLink"] a p, .main [data-testid="stPageLink"] a p { font-family: 'DM Mono', monospace !important; font-size: 10.5px !important; letter-spacing: 0.08em; text-transform: uppercase; color: #4f8fe0; }

/* Charts + tables */
[data-testid="stPlotlyChart"] { background: #0a1520; border: 1px solid rgba(255,255,255,0.07); border-radius: 8px; padding: 6px; }
[data-testid="stDataFrame"] { background: #0a1520; border: 1px solid rgba(255,255,255,0.07); border-radius: 8px; }

/* Radio as segmented chips */
[data-testid="stRadio"] div[role="radiogroup"] { gap: 6px; }
[data-testid="stRadio"] label { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 4px; padding: 3px 12px; }
[data-testid="stRadio"] label p { font-family: 'DM Mono', monospace !important; font-size: 10px !important; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stRadio"] label:has(input:checked) { background: rgba(79,143,224,0.22); border-color: rgba(79,143,224,0.7); }
[data-testid="stRadio"] label:has(input:checked) p { color: #ffffff !important; }
/* Hide the radio dot so range selectors read as chips */
[data-testid="stRadio"] label > div:first-child:not(:has(p)) { display: none; }

/* Alert banner */
.sir-alert { display:flex; align-items:center; gap:12px; flex-wrap:wrap; background:#0a1520; border:1px solid rgba(255,255,255,0.07); border-left:3px solid #4f8fe0; border-radius:8px; padding:10px 14px; margin:0 0 6px; }
.sir-alert .dot { width:8px; height:8px; border-radius:50%; flex:none; }
.sir-alert .lead { font-family:'Barlow',sans-serif; font-weight:600; font-size:13px; color:#fff; white-space:nowrap; }
.sir-alert .txt { font-family:'Barlow',sans-serif; font-size:13px; color:rgba(255,255,255,0.7); flex:1 1 300px; min-width:0; }
.sir-alert .when { font-family:'DM Mono',monospace; font-size:10px; color:#4a7a90; letter-spacing:0.06em; text-transform:uppercase; white-space:nowrap; }
.mta-bullet { display:inline-flex; align-items:center; justify-content:center; border-radius:50%; font-family:'Helvetica Neue',Helvetica,Arial,sans-serif; font-weight:700; flex:none; vertical-align:middle; line-height:1; }

/* Tabs */
button[data-baseweb="tab"] p { font-family: 'DM Mono', monospace !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.08em; }

/* Alerts */
[data-testid="stAlert"] { border-radius: 8px; font-family: 'Barlow', sans-serif; }

hr { border-color: rgba(255,255,255,0.06); }
</style>
""")

def eyebrow(text, color=YELLOW, mb=6):
    st.markdown(
        f"<p style=\"font-family:'DM Mono',monospace;font-size:10px;color:{color};"
        f"letter-spacing:0.16em;text-transform:uppercase;margin:0 0 {mb}px;\">{text}</p>",
        unsafe_allow_html=True)

def page_header(num, title, tagline, subtitle=None):
    st.markdown(f"""
<div style="margin:2px 0 18px;">
  <p style="font-family:'DM Mono',monospace;font-size:10px;color:{YELLOW};letter-spacing:0.16em;text-transform:uppercase;margin:0 0 6px;">{num} · {title}</p>
  <h1 style="font-family:'Barlow Condensed',sans-serif;font-weight:800;font-size:38px;line-height:1;color:#fff;text-transform:uppercase;margin:0;">{tagline}</h1>
  {f'<p style="font-family:Barlow,sans-serif;font-size:13.5px;color:rgba(255,255,255,0.45);margin:8px 0 0;">{subtitle}</p>' if subtitle else ''}
</div>""", unsafe_allow_html=True)

def breadcrumb(page_label, prev=None, nxt=None):
    """Top bar: SIR / OTP_INTELLIGENCE / PAGE with prev/next links."""
    left, p, n = st.columns([6, 2, 2])
    with left:
        st.markdown(
            f"<p style=\"font-family:'DM Mono',monospace;font-size:10px;color:{MUTED};"
            f"letter-spacing:0.1em;text-transform:uppercase;margin:6px 0 0;\">"
            f"SIR / OTP_INTELLIGENCE / <span style='color:{YELLOW};'>{page_label}</span></p>",
            unsafe_allow_html=True)
    if prev:
        with p:
            st.page_link(prev[0], label=f"← {prev[1]}")
    if nxt:
        with n:
            st.page_link(nxt[0], label=f"{nxt[1]} →")
    st.markdown("<div style='border-bottom:1px solid rgba(255,255,255,0.06);margin:6px 0 18px;'></div>",
                unsafe_allow_html=True)

def chart_title(text):
    eyebrow(text, color="#4a7a90", mb=4)


def bullet(text, bg=MTA_BLUE, fg="#ffffff", size=22):
    """MTA route-bullet style circle badge, returned as an HTML string."""
    fs = round(size * (0.42 if len(text) > 2 else 0.5), 1)
    return (f'<span class="mta-bullet" style="width:{size}px;height:{size}px;background:{bg};'
            f'color:{fg};font-size:{fs}px;">{text}</span>')


def disclaimer_strip():
    st.markdown(
        "<div style=\"display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;"
        "font-family:'DM Mono',monospace;font-size:9.5px;letter-spacing:0.08em;text-transform:uppercase;"
        "color:#4a7a90;margin:0 0 10px;\">"
        "<span>Staten Island Railway OTP explorer</span>"
        "<span>Independent project · Not an official MTA service</span></div>",
        unsafe_allow_html=True)


RANGE_YEARS = {"1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5, "10Y": 10, "All": None}


def range_chips(key, options=("1Y", "3Y", "All"), default="All"):
    """Horizontal chip selector for a time range. Returns years (int) or None for all."""
    choice = st.radio("Range", list(options), index=list(options).index(default),
                      horizontal=True, label_visibility="collapsed", key=key)
    return RANGE_YEARS[choice]
