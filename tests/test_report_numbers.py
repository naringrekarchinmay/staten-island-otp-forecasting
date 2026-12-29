"""Every number reported in README.md and reports/paper.md must come from a committed CSV.

The old course report drifted from its own outputs without anyone noticing: it
carried prediction-interval bounds of -3.13/+3.36 where the CSV says
-3.03/+3.30, a sample size of 241 where the data has 246, and a cross-validation
standard deviation of 0.5936 where the CSV says 0.5621. Those numbers were
hand-typed once and never rechecked. This module makes the "verify against a
committed CSV" convention mechanical.

A results table opts in by preceding itself with an HTML comment naming its
source, which renders as nothing on GitHub:

    <!-- verify: source=outputs/reports/phase22_rolling_origin_summary.csv;
         key=Model; check=MAE:MAE, RMSE:RMSE -->

`check` maps a markdown column heading to the CSV column that backs it.
Unmapped columns are not asserted, so a column holding nominal or derived
values (an expected coverage level, a test period) does not need a source.

Comparison is at the precision actually written. A cell reading 1.37 is
correct if the CSV value rounds to 1.37. Exact float equality is deliberately
not used: rebuilding the Phase 23 reports from identical inputs moves values by
~1e-13 through floating-point summation order alone, so an exact test would
fail for reasons that have nothing to do with the document being wrong.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
PAPER = REPO_ROOT / "reports" / "paper.md"

ANCHOR_RE = re.compile(r"<!--\s*verify:\s*(.*?)\s*-->", re.DOTALL)
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")

# Markdown labels that read better in prose than the CSV's own label.
# Keys and values are both normalized before lookup.
ROW_ALIASES = {
    "xgboostbase": "xgboost",
    "xgboostfair": "xgboostfair",
    "3monthmovingaverage": "3monthma",
    "6monthmovingaverage": "6monthma",
    "xgboostweatheroracle": "xgboostweatheroracle",
    "xgboostweatheroperational": "xgboostweatheroperational",
    "averagemae": "mae",
    "averagermse": "rmse",
    "averager2": "r2",
    "averagemape": "mape",
    "autumnoctnov21origins": "autumnoctnov",
    "restoftheyear103origins": "restofyear",
}


def normalize(label: str) -> str:
    """Collapse a label to comparable form: lowercase alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", label.strip().lower().replace("²", "2"))


def clean_cell(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def first_number(cell: str) -> tuple[float, int] | None:
    """Return (value, decimals_written) for the first number in a cell, or None."""
    match = NUMBER_RE.search(clean_cell(cell))
    if match is None:
        return None
    text = match.group(0)
    decimals = len(text.split(".")[1]) if "." in text else 0
    return float(text), decimals


def parse_anchor(body: str) -> dict[str, str]:
    """Parse `name=value` fields out of a verify anchor.

    Fields are separated by semicolons rather than whitespace because a markdown
    column heading may contain spaces ("Median AE:MedianAE") and the column map
    is comma separated, so neither space nor comma can also delimit fields.
    """
    fields: dict[str, str] = {}
    for chunk in body.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise AssertionError(f"verify anchor field is not name=value: {chunk!r}")
        name, _, value = chunk.partition("=")
        fields[name.strip()] = " ".join(value.split())
    return fields


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def anchored_tables(text: str) -> list[tuple[dict[str, str], list[str], list[list[str]]]]:
    """Find every verify anchor and the markdown table that follows it."""
    found = []
    for anchor in ANCHOR_RE.finditer(text):
        fields = parse_anchor(anchor.group(1))
        rest = text[anchor.end():]
        lines = [line for line in rest.split("\n")]
        # Skip blank lines between the anchor and its table.
        start = 0
        while start < len(lines) and not lines[start].strip():
            start += 1
        table = []
        for line in lines[start:]:
            if not line.strip().startswith("|"):
                break
            table.append(line)
        if len(table) < 3:
            raise AssertionError(f"verify anchor is not followed by a table: {fields}")
        cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in table]
        header, body = cells[0], cells[2:]
        found.append((fields, header, body))
    return found


def check_table(
    fields: dict[str, str],
    header: list[str],
    rows: list[list[str]],
    root: Path = REPO_ROOT,
) -> list[str]:
    """Return a list of human-readable problems for one anchored table."""
    problems: list[str] = []
    sources = [root / p for p in fields["source"].split(",")]
    for path in sources:
        if not path.exists():
            return [f"source CSV does not exist: {path}"]

    tables = {path: load_csv(path) for path in sources}
    key_col = fields["key"]
    mapping = [[part.strip() for part in pair.split(":", 1)] for pair in fields["check"].split(",")]

    for md_col, csv_col in mapping:
        if md_col not in header:
            problems.append(f"column {md_col!r} named in anchor is not in the table header {header}")

    for row in rows:
        if len(row) != len(header):
            problems.append(f"row has {len(row)} cells, header has {len(header)}: {row}")
            continue
        md_label = clean_cell(row[0])
        wanted = normalize(md_label)

        for md_col, csv_col in mapping:
            if md_col not in header:
                continue
            cell = row[header.index(md_col)]
            parsed = first_number(cell)
            if parsed is None:
                # e.g. "reference" for the model the others are compared against.
                # It makes no numeric claim, and the reference model has no row
                # in a paired-comparison CSV, so do not demand one.
                continue
            written, decimals = parsed
            source = next(
                (p for p in sources if csv_col in tables[p][0] and key_col in tables[p][0]),
                None,
            )
            if source is None:
                problems.append(f"no source CSV has both {key_col!r} and {csv_col!r}")
                continue
            _, records = tables[source]
            # Prefer an exact label match; fall back to an alias only when the
            # CSV does not already carry the label the document uses. Phase 13
            # spells out "3-Month Moving Average" while Phase 22 abbreviates it
            # to "3-Month MA", so aliasing must never pre-empt an exact hit.
            match = next((r for r in records if normalize(r[key_col]) == wanted), None)
            if match is None and wanted in ROW_ALIASES:
                aliased = ROW_ALIASES[wanted]
                match = next((r for r in records if normalize(r[key_col]) == aliased), None)
            if match is None:
                available = [normalize(r[key_col]) for r in records]
                problems.append(
                    f"row {md_label!r} (normalized {wanted!r}) not found in "
                    f"{source.name}; available: {available}"
                )
                continue

            raw = match[csv_col]
            if raw == "":
                problems.append(f"{md_label} / {md_col}: document writes {written} but {source.name} is empty")
                continue
            actual = float(raw)
            tolerance = 0.5 * 10 ** (-decimals) + 1e-9
            if not math.isclose(written, actual, abs_tol=tolerance):
                problems.append(
                    f"{md_label} / {md_col}: document says {written} but "
                    f"{source.name}:{csv_col} is {actual} "
                    f"(rounds to {round(actual, decimals)})"
                )
    return problems


# --------------------------------------------------------------------------
# The checker must be able to fail. These two tests prove it.
# --------------------------------------------------------------------------

# The fixture reads the archived 2026-06 results, which never change, so these
# self-tests do not break each time a data refresh moves the live CSVs.
GOOD_TABLE = """<!-- verify: source=outputs/reports/vintages/2026-06/phase22_rolling_origin_summary.csv; key=Model; check=MAE:MAE -->

| Model | MAE |
| ----- | --: |
| SARIMA | 1.37 |
"""

BAD_TABLE = GOOD_TABLE.replace("1.37", "1.31")


def test_checker_accepts_a_correct_value():
    fields, header, rows = anchored_tables(GOOD_TABLE)[0]
    assert check_table(fields, header, rows) == []


def test_checker_rejects_a_wrong_value():
    fields, header, rows = anchored_tables(BAD_TABLE)[0]
    problems = check_table(fields, header, rows)
    assert problems, "checker passed a value that does not match its CSV"
    assert "1.31" in problems[0] and "1.3723" in problems[0]


def test_checker_rejects_a_wrong_value_only_beyond_written_precision():
    """1.4 is a correct rounding of 1.3723 at one decimal; 1.3 is not."""
    one_dp_ok = GOOD_TABLE.replace("1.37", "1.4")
    one_dp_bad = GOOD_TABLE.replace("1.37", "1.3")
    fields, header, rows = anchored_tables(one_dp_ok)[0]
    assert check_table(fields, header, rows) == []
    fields, header, rows = anchored_tables(one_dp_bad)[0]
    assert check_table(fields, header, rows)


# --------------------------------------------------------------------------
# The documents
# --------------------------------------------------------------------------


def test_readme_has_anchored_tables():
    tables = anchored_tables(README.read_text())
    assert len(tables) >= 8, (
        f"expected every README results table to declare its source, found {len(tables)}"
    )


def test_readme_tables_match_their_sources():
    problems = []
    for fields, header, rows in anchored_tables(README.read_text()):
        problems += [f"README: {p}" for p in check_table(fields, header, rows)]
    assert not problems, "\n".join(problems)


# The paper is written in Phase C of docs/plans/2026-09-13-paper-draft.md. These
# tests were confirmed failing against the absent file before being gated, and
# they arm themselves the moment the file appears, so the paper cannot be added
# without anchored, CSV-backed tables. The gate is deliberately on existence
# only: once reports/paper.md exists, nothing here can be skipped.
paper_required = pytest.mark.skipif(
    not PAPER.exists(), reason="reports/paper.md not written yet (Phase C)"
)


@paper_required
def test_paper_has_anchored_tables():
    tables = anchored_tables(PAPER.read_text())
    assert len(tables) >= 6, (
        f"expected every paper results table to declare its source, found {len(tables)}"
    )


@paper_required
def test_paper_tables_match_their_sources():
    problems = []
    for fields, header, rows in anchored_tables(PAPER.read_text()):
        problems += [f"paper: {p}" for p in check_table(fields, header, rows)]
    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------
# Prose numbers, which is where the old report actually went wrong
# --------------------------------------------------------------------------

DOCUMENTS = [("README.md", README), ("reports/paper.md", PAPER)]


def existing_documents():
    return [(name, path) for name, path in DOCUMENTS if path.exists()]


RETIRED_CLAIMS = [
    (r"18\.7\s*%", "the retired single-window '+18.7%' headline"),
    (r"\b241\s+(?:monthly\s+)?(?:observations|rows|months)", "the 2026-01 7-Day row count (the data has 251)"),
    (r"\b246\s+(?:monthly\s+)?(?:observations|rows|months)", "the 2026-06 7-Day row count (the data has 251)"),
    (r"(?<![A-Za-z0-9])[-\u2212]\s?3\.13\b", "the old 80% interval lower bound (CSV says -3.0296)"),
    (r"(?<![A-Za-z0-9])[-\u2212]\s?4\.48\b", "the old 90% interval lower bound (CSV says -3.873)"),
    (r"\b2\.1107\b", "the old CV mean MAE (CSV says 2.1111)"),
    (r"\b0\.5936\b", "the old CV standard deviation (CSV says 0.5621)"),
    (r"width\D{0,20}6\.30\b", "the old 80% interval width (CSV says 6.1501)"),
    (r"width\D{0,20}8\.18\b", "the old 90% interval width (CSV says 7.4622)"),
    (r"\b1\.2087\b", "the 2026-01 Phase 13 XGBoost MAE (this vintage gives 0.9837)"),
    (r"\b1\.6456\b", "the 2026-06 Phase 13 XGBoost MAE (this vintage gives 0.9837)"),
    (r"\b2\.11\s*\u00b1\s*0\.56\b", "the 2026-06 CV MAE (CSV says 2.08 \u00b1 0.59)"),
    (r"\b19 of (?:the )?20\b", "the 2026-06 November count (now 20 of the 21 Novembers)"),
]

# Citing a retired number is allowed when the sentence marks it as history. That
# is the point of the Phase 13 fragility narrative: the paper has to be able to
# say what the old claim was in order to retire it.
HISTORICAL_MARKERS = (
    "earlier", "previous", "prior", "old", "retired", "superseded", "no longer",
    "used to", "once ", "former", "did not survive", "reversed", "the next put",
    "had shown", "was withdrawn",
)


def enclosing_sentence(text: str, position: int) -> str:
    start = max(text.rfind(". ", 0, position), text.rfind("\n", 0, position)) + 1
    end_candidates = [i for i in (text.find(". ", position), text.find("\n", position)) if i != -1]
    end = min(end_candidates) if end_candidates else len(text)
    return text[start:end].strip()


@pytest.mark.parametrize("name,path", DOCUMENTS)
def test_retired_claims_are_absent(name, path):
    if not path.exists():
        pytest.skip(f"{name} not written yet")
    text = path.read_text()
    hits = []
    for pattern, description in RETIRED_CLAIMS:
        for match in re.finditer(pattern, text):
            sentence = enclosing_sentence(text, match.start())
            if any(marker in sentence.lower() for marker in HISTORICAL_MARKERS):
                continue
            line = text[: match.start()].count("\n") + 1
            hits.append(f"{name}:{line}: {description}\n    {sentence}")
    assert not hits, (
        "A retired number is stated as if it were current. If the intent is to "
        "describe the old claim, say so in the same sentence.\n" + "\n".join(hits)
    )


def test_data_description_counts_match_the_data():
    cleaned = REPO_ROOT / "data" / "raw" / "cleaned_staten_island_otp.csv"
    _, rows = load_csv(cleaned)
    seven_day = [r for r in rows if r["Day Time"].strip() == "7-Day"]
    # Pinned to the 2026-11 vintage (retrieved 2026-12-14). A refresh must update
    # these and the documents together.
    assert len(rows) == 1255
    assert len(seven_day) == 251
    assert seven_day[0]["Month"].startswith("2006-01")
    assert seven_day[-1]["Month"].startswith("2026-11")

    for name, path in existing_documents():
        text = path.read_text()
        assert "251" in text, f"{name} does not state the 7-Day sample size (251)"
        assert "2026-11" in text or "November 2026" in text, f"{name} does not state the data vintage end"


def test_headline_improvement_over_baseline_is_derived_from_the_csv():
    """The XGBoost-vs-naive percentage in the documents must follow from the rolling-origin MAEs."""
    _, rows = load_csv(REPO_ROOT / "outputs" / "reports" / "phase22_rolling_origin_summary.csv")
    mae = {r["Model"]: float(r["MAE"]) for r in rows}
    improvement = (mae["Naive"] - mae["XGBoost"]) / mae["Naive"] * 100
    assert round(improvement) == 29, f"XGBoost is now {improvement:.1f}% better than naive"
    for name, path in existing_documents():
        assert f"{round(improvement)}% lower MAE" in path.read_text(), (
            f"{name} must state XGBoost's margin over naive as {round(improvement)}% lower MAE"
        )


def test_autumn_percentage_gain_is_derived_from_the_csv():
    """The Phase 24 percentage gain must follow from the two MAEs."""
    _, rows = load_csv(REPO_ROOT / "outputs" / "reports" / "phase24_autumn_comparison.csv")
    mae = {r["Model"]: float(r["MAE"]) for r in rows}
    gain = (mae["XGBoost + is_autumn"] - mae["XGBoost"]) / mae["XGBoost"] * 100
    assert round(gain, 1) == -8.1, f"the '-8.1%' claim no longer holds: computed {gain:.2f}%"
    for name, path in existing_documents():
        assert "-8.1%" in path.read_text(), f"{name} does not state the autumn gain (-8.1%)"


def test_november_effect_prose_matches_the_csv():
    _, rows = load_csv(REPO_ROOT / "outputs" / "reports" / "phase24_november_effect.csv")
    by_month = {int(r["Month_Number"]): r for r in rows}
    november = by_month[11]
    others = [r for m, r in by_month.items() if m != 11]

    assert round(float(november["Mean_OTP"]), 1) == 88.1
    rest = sum(float(r["Mean_OTP"]) for r in others) / len(others)
    assert round(rest, 1) == 96.3
    assert round(rest - float(november["Mean_OTP"]), 1) == 8.2
    assert round(float(november["Std_OTP"]), 1) == 4.9
    for name, path in existing_documents():
        text = path.read_text()
        for stated in ("88.1%", "96.3%", "8.2-point", "4.9 points"):
            assert stated in text, f"{name} must state the November effect as {stated!r}"

    # The "worst month in N of M years" claim: the denominator is the number of
    # Novembers in the series, not the number of calendar years the series spans.
    worst = int(november["years_worst"])
    novembers = int(november["N"])
    assert worst == 20
    for name, path in existing_documents():
        text = path.read_text()
        pattern = rf"\b{worst} of (?:the )?{novembers}\b"
        assert re.search(pattern, text), (
            f"{name} must say '{worst} of {novembers}' Novembers. The series spans 21 calendar "
            f"years but contains only {novembers} Novembers, so '{worst} of 21' overstates the "
            f"denominator."
        )


def test_interval_check_and_window_study_prose_matches_the_csvs():
    """The Phase 27 and Phase 28 figures quoted in the README."""
    reports = REPO_ROOT / "outputs" / "reports"
    _, coverage = load_csv(reports / "phase27_interval_coverage.csv")
    by_level = {
        level: {r["Model"]: float(r["Coverage_Percentage"]) for r in coverage if r["Level"] == level}
        for level in ("80", "90")
    }
    low80, high80 = min(by_level["80"].values()), max(by_level["80"].values())
    low90, high90 = min(by_level["90"].values()), max(by_level["90"].values())

    _, margins = load_csv(reports / "phase28_window_margin_summary.csv")
    holdout = next(r for r in margins if r["Study"].startswith("b"))
    _, models = load_csv(reports / "phase28_window_model_summary.csv")
    baseline_wins = sum(
        int(r["Wins"]) for r in models
        if r["Study"].startswith("b") and r["Model"] in ("Naive", "3-Month MA", "6-Month MA")
    )
    windows = int(holdout["Windows"])

    text = README.read_text()
    for stated in (
        f"XGBoost {by_level['80']['XGBoost']:.0f}% at 80%, {by_level['90']['XGBoost']:.0f}% at 90%",
        f"from {low80:.0f}% to {high80:.0f}% and from {low90:.0f}% to {high90:.0f}%",
        f"in {float(holdout['Differs_From_Full_Sample_Pct']):.0f}% of",
        f"{100 * baseline_wins / windows:.0f}% of windows, {baseline_wins} of {windows}",
    ):
        assert stated in text, f"README must state {stated!r}"


def test_headline_summary_prose_matches_the_csvs():
    """The README headline table states CV spread and coverage in prose."""
    _, cv = load_csv(REPO_ROOT / "outputs" / "reports" / "phase14_timeseries_cv_summary.csv")
    mae_row = next(r for r in cv if r["Metric"] == "MAE")
    mean, sd = float(mae_row["Mean"]), float(mae_row["Standard_Deviation"])

    _, intervals = load_csv(REPO_ROOT / "outputs" / "reports" / "phase15_prediction_interval_summary.csv")
    coverage = {r["Interval"]: float(r["Coverage_Percentage"]) for r in intervals}

    for name, path in existing_documents():
        text = path.read_text()
        expected = f"{mean:.2f} ± {sd:.2f}"
        assert expected in text, (
            f"{name} must state the cross-validated MAE as {expected!r}. "
            f"The CSV gives mean {mean} and standard deviation {sd}."
        )
        for label, value in coverage.items():
            assert f"{value:.1f}%" in text, (
                f"{name} must state {label} observed coverage as {value:.1f}%"
            )
