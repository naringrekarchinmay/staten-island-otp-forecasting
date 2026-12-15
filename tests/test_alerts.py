"""SIR alert parsing from the MTA GTFS-realtime alerts feed (no network)."""
from shared import alerts

NOW = 1_800_000_000


def _ent(eid, route, periods, text, alert_type="Delays"):
    return {
        "id": eid,
        "alert": {
            "active_period": periods,
            "informed_entity": [{"agency_id": "MTASBWY", "route_id": route}],
            "header_text": {"translation": [
                {"text": f"<p>{text}</p>", "language": "en-html"},
                {"text": text, "language": "en"},
            ]},
            "transit_realtime.mercury_alert": {"alert_type": alert_type},
        },
    }


FEED = {"entity": [
    _ent("future", "SI", [{"start": NOW + 7200, "end": NOW + 9000}], "[SIR] planned work", "Planned Work"),
    _ent("q", "Q", [{"start": NOW - 60}], "[Q] trains delayed"),
    _ent("active", "SI", [{"start": NOW - 600, "end": NOW + 600}], "[SIR] trains delayed"),
    _ent("expired", "SI", [{"start": NOW - 9000, "end": NOW - 7200}], "[SIR] old notice"),
    _ent("open", "SI", [{"start": NOW - 300}], "[SIR] boarding change", "Boarding Change"),
    _ent("entrance", "SI", [{"start": NOW - 90 * 86400, "end": NOW + 90 * 86400}],
         "New Dorp entrance closed", "Station Notice"),
]}


def test_keeps_only_sir_alerts():
    ids = {a["id"] for a in alerts.parse_sir_alerts(FEED, NOW)}
    assert ids == {"future", "active", "expired", "open", "entrance"}


def test_active_flags_and_open_ended_period():
    by_id = {a["id"]: a for a in alerts.parse_sir_alerts(FEED, NOW)}
    assert by_id["active"]["active"] and by_id["open"]["active"]
    assert not by_id["future"]["active"] and by_id["future"]["upcoming"]
    assert not by_id["expired"]["active"] and not by_id["expired"]["upcoming"]
    assert by_id["open"]["end"] is None


def test_active_newest_first_then_rest_by_start():
    order = [a["id"] for a in alerts.parse_sir_alerts(FEED, NOW)]
    assert order == ["open", "active", "entrance", "expired", "future"]


def test_facility_notices_are_not_service_alerts():
    by_id = {a["id"]: a for a in alerts.parse_sir_alerts(FEED, NOW)}
    assert by_id["entrance"]["active"] and not by_id["entrance"]["service"]
    assert by_id["active"]["service"] and by_id["open"]["service"]


def test_stamp_adds_year_only_outside_this_year():
    from datetime import datetime
    this_year = datetime.now(alerts.NY).year
    jan_now = datetime(this_year, 1, 5, 9, 0, tzinfo=alerts.NY).timestamp()
    jan_next = datetime(this_year + 1, 1, 5, 9, 0, tzinfo=alerts.NY).timestamp()
    assert alerts._stamp(jan_now) == "Jan 5, 9:00 AM"
    assert alerts._stamp(jan_next) == f"Jan 5 {this_year + 1}, 9:00 AM"


def test_picks_plain_english_text_and_type():
    a = next(a for a in alerts.parse_sir_alerts(FEED, NOW) if a["id"] == "open")
    assert a["headline"] == "[SIR] boarding change"
    assert a["alert_type"] == "Boarding Change"


def test_headline_html_escapes_and_renders_bullet():
    out = alerts._headline_html("[SIR] <b>x</b> & y")
    assert "&lt;b&gt;" in out and "&amp;" in out and "mta-bullet" in out


def test_offline_env_skips_network(monkeypatch):
    monkeypatch.setenv("SIR_ALERTS_OFFLINE", "1")
    alerts.fetch_sir_alerts.clear()
    assert alerts.fetch_sir_alerts() is None
