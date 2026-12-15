"""Live Staten Island Railway service alerts from MTA's public GTFS-realtime feed.

This is the dashboard's only live external source; everything else comes from
repo artifacts. Any failure hides the banner instead of breaking the page.
"""
import html
import json
import os
import re
import time
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from shared.styles import bullet, GREEN, AMBER, SKY

FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/camsys%2Fall-alerts.json"
SIR_ROUTE_ID = "SI"
NY = ZoneInfo("America/New_York")
# Facility notices (closed entrances, elevators) don't affect train running, so they
# are listed in the expander but not counted in the banner. TransitIQ does the same.
FACILITY_TYPES = ("station notice", "elevator", "escalator")


def _english(text_block):
    """Plain-English text from a GTFS-RT TranslatedString (skips the en-html variant)."""
    translations = (text_block or {}).get("translation", [])
    for t in translations:
        if t.get("language") == "en":
            return t.get("text", "").strip()
    return translations[0].get("text", "").strip() if translations else ""


def parse_sir_alerts(feed, now):
    """SIR alerts from a parsed feed: active ones newest first, then the rest by start.

    An alert is active when any period has started and not yet ended
    (a period with no end is open-ended). `service` is False for facility notices.
    """
    out = []
    for ent in feed.get("entity", []):
        alert = ent.get("alert") or {}
        routes = {ie.get("route_id") for ie in alert.get("informed_entity", [])}
        if SIR_ROUTE_ID not in routes:
            continue
        periods = alert.get("active_period") or [{}]
        active = any(p.get("start", 0) <= now and (p.get("end") is None or now <= p["end"])
                     for p in periods)
        upcoming = [p for p in periods if p.get("start", 0) > now]
        current = next((p for p in periods if p.get("start", 0) <= now
                        and (p.get("end") is None or now <= p["end"])), None)
        shown = current or (min(upcoming, key=lambda p: p["start"]) if upcoming else periods[-1])
        alert_type = (alert.get("transit_realtime.mercury_alert") or {}).get("alert_type", "")
        out.append({
            "id": ent.get("id", ""),
            "headline": _english(alert.get("header_text")),
            "alert_type": alert_type,
            "service": not alert_type.lower().startswith(FACILITY_TYPES),
            "start": shown.get("start"),
            "end": shown.get("end"),
            "active": active,
            "upcoming": bool(upcoming) and not active,
        })
    out.sort(key=lambda a: (not a["active"], -(a["start"] or 0) if a["active"] else (a["start"] or 0)))
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_sir_alerts():
    """(alerts, checked_at_epoch) or None. Failures are returned, so they are cached too."""
    if os.environ.get("SIR_ALERTS_OFFLINE") == "1":
        return None
    try:
        req = urllib.request.Request(FEED_URL, headers={"User-Agent": "sir-otp-dashboard"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            feed = json.load(resp)
        now = int(time.time())
        return parse_sir_alerts(feed, now), now
    except Exception:
        return None


def _fmt_time(epoch, fmt="%-I:%M %p"):
    return datetime.fromtimestamp(epoch, NY).strftime(fmt)


def _headline_html(text, limit=None):
    if limit and len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    safe = html.escape(text)
    return re.sub(r"\[SIR\]", bullet("SIR", size=18), safe)


def _stamp(epoch):
    """'Dec 15, 9:45 AM', with the year added when it isn't this year."""
    dt = datetime.fromtimestamp(epoch, NY)
    fmt = "%b %-d, %-I:%M %p" if dt.year == datetime.now(NY).year else "%b %-d %Y, %-I:%M %p"
    return dt.strftime(fmt)


def _period(a):
    if not a["start"]:
        return ""
    if not a["end"]:
        return f"From {_stamp(a['start'])}"
    return f"{_stamp(a['start'])} – {_stamp(a['end'])}"


def render_alert_banner():
    result = fetch_sir_alerts()
    if result is None:
        return
    alerts, checked = result
    active = [a for a in alerts if a["active"] and a["service"]]
    upcoming = [a for a in alerts if a["upcoming"] and a["service"]]
    checked_txt = f"Checked {_fmt_time(checked)} ET"

    if active:
        n = len(active)
        lead = f"{n} active SIR service alert{'s' if n > 1 else ''}"
        body = _headline_html(active[0]["headline"], limit=110)
        dot = AMBER
    else:
        lead = "No active SIR service alerts"
        body = (f"Next planned: {_headline_html(upcoming[0]['headline'], limit=90)} · "
                f"{_fmt_time(upcoming[0]['start'], '%b %-d')}") if upcoming else "Good service reported."
        dot = GREEN

    st.markdown(f"""
<div class="sir-alert">
  <span class="dot" style="background:{dot};box-shadow:0 0 6px {dot};"></span>
  <span class="lead">{lead}</span>
  <span class="txt">{body}</span>
  <span class="when">{checked_txt} · MTA GTFS-RT</span>
</div>""", unsafe_allow_html=True)

    if alerts:
        with st.expander(f"All SIR alerts ({len(alerts)})"):
            for a in alerts:
                status = "Active" if a["active"] else ("Planned" if a["upcoming"] else "Ended")
                color = AMBER if a["active"] else SKY
                st.markdown(
                    f"<div style=\"margin:0 0 10px;\"><span style=\"font-family:'DM Mono',monospace;font-size:10px;"
                    f"color:{color};letter-spacing:0.08em;text-transform:uppercase;\">{status}"
                    f"{' · ' + html.escape(a['alert_type']) if a['alert_type'] else ''} · {html.escape(_period(a))}</span>"
                    f"<div style=\"font-family:'Barlow',sans-serif;font-size:13.5px;color:#fff;margin-top:2px;\">"
                    f"{_headline_html(a['headline'])}</div></div>",
                    unsafe_allow_html=True)
