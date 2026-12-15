"""SIR OTP Intelligence Platform — multi-page entry point (Dispatch design, MTA colors)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from shared.styles import inject_styles, disclaimer_strip, bullet, MTA_BLUE
from shared.alerts import render_alert_banner

st.set_page_config(
    page_title="SIR OTP Intelligence",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

PAGES = [
    ("views/home.py", "01  Home", "home", True),
    ("views/health.py", "02  System Health", "health", False),
    ("views/trends.py", "03  OTP Trends", "trends", False),
    ("views/forecast.py", "04  AI Forecast", "forecast", False),
    ("views/scenario.py", "05  Scenario Lab", "scenario", False),
    ("views/research.py", "06  Research", "research", False),
]

nav = st.navigation(
    [st.Page(f, title=t, url_path=u, default=d) for f, t, u, d in PAGES],
    position="hidden",
)

with st.sidebar:
    st.markdown(f"""
<div style="display:flex;align-items:center;gap:10px;padding:8px 0 14px;">
  {bullet("SIR", MTA_BLUE, size=40)}
  <div>
    <div style="font-family:'Barlow Condensed',sans-serif;font-weight:700;font-size:15px;color:#fff;text-transform:uppercase;line-height:1.1;">Staten Island</div>
    <div style="font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:11px;color:#3a6a80;text-transform:uppercase;letter-spacing:0.06em;">Railway</div>
  </div>
</div>
<div style="font-family:'DM Mono',monospace;font-size:9px;color:#24506a;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:14px;border-top:1px solid rgba(255,255,255,0.05);padding-top:12px;">OTP Intelligence Platform</div>
""", unsafe_allow_html=True)

    # Streamlit gives the current link no stable attribute, so key each link's
    # container and point the active-pill CSS at the current page's key.
    active = f"[data-testid='stSidebar'] .st-key-nav_{nav.url_path or 'home'} [data-testid='stPageLink'] a"
    st.html(f"<style>{active} {{ background: rgba(79,143,224,0.18) !important; "
            f"box-shadow: inset 3px 0 0 #4f8fe0; }} {active} p {{ color: #ffffff !important; }}</style>")
    for f, t, u, _ in PAGES:
        with st.container(key=f"nav_{u}"):
            st.page_link(f, label=t)

    st.markdown("<div style='border-top:1px solid rgba(255,255,255,0.05);margin:18px 0 12px;'></div>", unsafe_allow_html=True)
    st.markdown("""
<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
  <div style="width:7px;height:7px;border-radius:50%;background:#22c55e;box-shadow:0 0 6px #22c55e;"></div>
  <span style="font-family:'DM Mono',monospace;font-size:10px;color:#22c55e;">System Live</span>
</div>
<div style="font-family:'DM Mono',monospace;font-size:9px;color:#245060;">MTA Open Data · 2006–2026</div>
""", unsafe_allow_html=True)

disclaimer_strip()
render_alert_banner()

nav.run()
