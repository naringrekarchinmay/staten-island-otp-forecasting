"""Smoke test: every dashboard page executes without raising."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = [
    "views/home.py",
    "views/health.py",
    "views/trends.py",
    "views/forecast.py",
    "views/scenario.py",
    "views/research.py",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
    at.run()
    at.switch_page(page)
    at.run()
    assert not at.exception, f"{page} raised: {[str(e.value) for e in at.exception]}"


def test_health_page_states_the_real_month_count():
    """The subtitle used to hard-code 246 months, which went stale on refresh."""
    import pandas as pd

    clean = pd.read_csv("data/raw/cleaned_staten_island_otp.csv")
    months = int((clean["Day Time"] == "7-Day").sum())
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
    at.run()
    at.switch_page("views/health.py")
    at.run()
    rendered = " ".join(str(m.value) for m in at.markdown)
    assert f"across {months} months of 7-Day service data" in rendered
