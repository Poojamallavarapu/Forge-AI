"""tests/test_tools.py – unit tests for tool implementations and tool-fit check."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from forgeai.tools.implementations import calculator, csv_lookup, current_date
from forgeai.tools.registry import check_tool_fit, list_tool_names

# ─── current_date ─────────────────────────────────────────────────────────────


def test_current_date_format() -> None:
    result = current_date()
    parts = result.split("-")
    assert len(parts) == 3
    assert len(parts[0]) == 4   # year
    assert len(parts[1]) == 2   # month
    assert len(parts[2]) == 2   # day


# ─── calculator ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("2 + 2", "4"),
        ("10 - 3", "7"),
        ("3 * 4", "12"),
        ("10 / 4", "2.5"),
        ("2 ** 10", "1024"),
        ("10 % 3", "1"),
        ("10 // 3", "3"),
        ("(2 + 3) * 4", "20"),
        ("-5 + 10", "5"),
    ],
)
def test_calculator_valid(expr: str, expected: str) -> None:
    assert calculator(expr) == expected


def test_calculator_rejects_import() -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        calculator("__import__('os').getcwd()")


def test_calculator_rejects_function_call() -> None:
    with pytest.raises(ValueError):
        calculator("abs(-1)")  # function call not in allowed nodes


def test_calculator_rejects_large_exponent() -> None:
    with pytest.raises(ValueError, match="Exponent"):
        calculator("2 ** 1000")


def test_calculator_rejects_long_expression() -> None:
    with pytest.raises(ValueError, match="too long"):
        calculator("1 + " * 200 + "1")


def test_calculator_syntax_error() -> None:
    with pytest.raises(ValueError, match="Syntax"):
        calculator("2 + + + 3 +++")


# ─── csv_lookup ───────────────────────────────────────────────────────────────


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Create a small temporary CSV for testing."""
    path = tmp_path / "parts.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["part_no", "description", "price", "stock"])
        writer.writeheader()
        writer.writerow({"part_no": "A001", "description": "Bolt M8", "price": "1.50", "stock": "100"})
        writer.writerow({"part_no": "A002", "description": "Nut M8", "price": "0.80", "stock": "200"})
        writer.writerow({"part_no": "A003", "description": "Washer", "price": "0.20", "stock": "500"})
        writer.writerow({"part_no": "A001", "description": "Bolt M8 (alt)", "price": "1.60", "stock": "50"})
    return path


def test_csv_lookup_exact_match(sample_csv: Path) -> None:
    results = csv_lookup(str(sample_csv), filters={"part_no": "A002"})
    assert len(results) == 1
    assert results[0]["description"] == "Nut M8"


def test_csv_lookup_multiple_results(sample_csv: Path) -> None:
    results = csv_lookup(str(sample_csv), filters={"part_no": "A001"})
    assert len(results) == 2


def test_csv_lookup_column_filter(sample_csv: Path) -> None:
    results = csv_lookup(
        str(sample_csv), filters={"part_no": "A001"}, columns=["part_no", "price"]
    )
    assert "description" not in results[0]
    assert "price" in results[0]


def test_csv_lookup_max_rows(sample_csv: Path) -> None:
    results = csv_lookup(str(sample_csv), filters={}, max_rows=2)
    assert len(results) <= 2


def test_csv_lookup_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        csv_lookup("/nonexistent/path/data.csv", filters={"col": "val"})


def test_csv_lookup_invalid_filter_column(sample_csv: Path) -> None:
    with pytest.raises(ValueError, match="not found in CSV"):
        csv_lookup(str(sample_csv), filters={"nonexistent_col": "val"})


def test_csv_lookup_no_match(sample_csv: Path) -> None:
    results = csv_lookup(str(sample_csv), filters={"part_no": "ZZZZ"})
    assert results == []


# ─── Tool registry ─────────────────────────────────────────────────────────────


def test_all_tools_registered() -> None:
    names = list_tool_names()
    for expected in ["current_date", "calculator", "csv_lookup", "weather"]:
        assert expected in names


# ─── Tool-fit check ───────────────────────────────────────────────────────────


def test_hr_brief_no_weather() -> None:
    brief = "Build an HR policy assistant for shore staff. Answer leave, conduct, and travel expense questions."
    fits, reason = check_tool_fit("weather", brief)
    assert fits is False, f"Weather should not fit HR brief. Reason: {reason}"


def test_hr_brief_no_csv() -> None:
    brief = "Build an HR policy assistant. The documents are PDF policy files."
    fits, reason = check_tool_fit("csv_lookup", brief)
    assert fits is False, f"csv_lookup should not fit pure-text HR brief. Reason: {reason}"


def test_hr_brief_allows_current_date() -> None:
    brief = "Build an HR assistant. Policies have effective dates and deadlines."
    fits, reason = check_tool_fit("current_date", brief)
    assert fits is True, f"current_date should fit date-mentioning HR brief. Reason: {reason}"


def test_spares_brief_gets_csv_lookup() -> None:
    brief = "Ship-spares procurement assistant. Query catalogue of parts by part number and price."
    fits, reason = check_tool_fit("csv_lookup", brief)
    assert fits is True, f"csv_lookup should fit spares catalogue brief. Reason: {reason}"


def test_spares_brief_gets_calculator() -> None:
    brief = "Spares assistant. Calculate total cost and quantity of parts from the price list."
    fits, reason = check_tool_fit("calculator", brief)
    assert fits is True, f"calculator should fit price-calculation brief. Reason: {reason}"


def test_spares_brief_no_weather() -> None:
    brief = "Spares assistant: query parts catalogue, calculate costs."
    fits, reason = check_tool_fit("weather", brief)
    assert fits is False, f"Weather should not fit spares brief. Reason: {reason}"


def test_weather_brief_gets_weather() -> None:
    brief = "Provide current weather and outdoor forecast for port operations."
    fits, reason = check_tool_fit("weather", brief)
    assert fits is True, f"weather should fit weather brief. Reason: {reason}"
