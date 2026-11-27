"""
forgeai/tools/implementations.py
─────────────────────────────────
Concrete implementations of the four registered tools.

Design rules
------------
- No `eval()` anywhere.
- All I/O is synchronous (called from sync node code).
- Each function validates its inputs and raises ValueError with a clear message
  rather than crashing with a bare exception.
"""

from __future__ import annotations

import ast
import csv
import operator
from datetime import date
from pathlib import Path
from typing import Any

# ─────────────────────────── current_date ────────────────────────────────────


def current_date() -> str:
    """
    Return today's date in ISO-8601 format (YYYY-MM-DD).

    No inputs required.
    """
    return date.today().isoformat()


# ─────────────────────────── calculator ──────────────────────────────────────

# Allowed AST node types for safe arithmetic
_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Num,        # Python < 3.8 literal
    ast.Constant,   # Python 3.8+ literal
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Mod,
    ast.FloorDiv,
)

_OPERATORS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate a safe AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Non-numeric constant: {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op_fn = _OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large (> 100) – possible DoS")
        result = op_fn(left, right)
        return float(result)
    if isinstance(node, ast.UnaryOp):
        op_fn = _OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_node(node.operand)))
    raise ValueError(f"Unsupported AST node type: {type(node).__name__}")


def calculator(expression: str) -> str:
    """
    Safely evaluate an arithmetic expression (no eval).

    Supports: +, -, *, /, **, %, //, and parentheses.
    Returns the numeric result as a string.

    Parameters
    ----------
    expression : arithmetic expression string, e.g. "3 * (4 + 2) / 2"

    Raises
    ------
    ValueError for unsafe or unsupported expressions.
    """
    expression = expression.strip()
    if len(expression) > 500:
        raise ValueError("Expression too long (> 500 characters)")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in expression: {exc}") from exc

    # Validate all nodes are safe
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(
                f"Unsafe node type '{type(node).__name__}' in expression. "
                "Only arithmetic operations are allowed."
            )

    result = _eval_node(tree)

    # Return clean number string
    if result == int(result) and abs(result) < 1e15:
        return str(int(result))
    return f"{result:.6g}"


# ─────────────────────────── csv_lookup ──────────────────────────────────────


def csv_lookup(
    filepath: str,
    filters: dict[str, str],
    columns: list[str] | None = None,
    max_rows: int = 10,
) -> list[dict[str, str]]:
    """
    Look up rows in a CSV file by exact column-value filters.

    Parameters
    ----------
    filepath : path to the CSV file
    filters  : {column_name: exact_value} – all must match (AND logic)
    columns  : columns to include in results; None means all columns
    max_rows : maximum number of rows to return (default 10, max 100)

    Returns
    -------
    List of dicts, each dict is a matching row.

    Raises
    ------
    ValueError for invalid inputs or missing columns.
    FileNotFoundError if the CSV does not exist.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")
    if not path.suffix.lower() == ".csv":
        raise ValueError(f"File is not a CSV: {filepath}")

    max_rows = min(max(1, max_rows), 100)

    results: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []

        fieldnames = list(reader.fieldnames)

        # Validate filter columns
        for col in filters:
            if col not in fieldnames:
                raise ValueError(
                    f"Filter column '{col}' not found in CSV. "
                    f"Available columns: {fieldnames}"
                )

        # Validate requested columns
        if columns:
            for col in columns:
                if col not in fieldnames:
                    raise ValueError(
                        f"Column '{col}' not found in CSV. "
                        f"Available columns: {fieldnames}"
                    )

        for row in reader:
            if all(
                str(row.get(col, "")).strip() == str(val).strip()
                for col, val in filters.items()
            ):
                if columns:
                    results.append({c: row[c] for c in columns if c in row})
                else:
                    results.append(dict(row))
                if len(results) >= max_rows:
                    break

    return results


# ─────────────────────────── weather ─────────────────────────────────────────


def weather(latitude: float, longitude: float) -> dict[str, Any]:
    """
    Fetch current weather using the open-meteo keyless API.

    Parameters
    ----------
    latitude  : decimal latitude
    longitude : decimal longitude

    Returns
    -------
    Dict with keys: temperature_c, wind_speed_kmh, weather_code, description

    Raises
    ------
    ValueError  for out-of-range coordinates.
    RuntimeError if the API call fails.
    """
    if not (-90 <= latitude <= 90):
        raise ValueError(f"Latitude {latitude} out of range [-90, 90]")
    if not (-180 <= longitude <= 180):
        raise ValueError(f"Longitude {longitude} out of range [-180, 180]")

    try:
        import httpx

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current_weather": "true",
        }
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        cw = data.get("current_weather", {})
        weather_code = int(cw.get("weathercode", 0))
        description = _wmo_description(weather_code)

        return {
            "temperature_c": cw.get("temperature"),
            "wind_speed_kmh": cw.get("windspeed"),
            "weather_code": weather_code,
            "description": description,
        }
    except Exception as exc:
        raise RuntimeError(f"Weather API call failed: {exc}") from exc


def _wmo_description(code: int) -> str:
    """Return a human-readable description for a WMO weather code."""
    _WMO: dict[int, str] = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Icy fog",
        51: "Light drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snow",
        73: "Moderate snow",
        75: "Heavy snow",
        80: "Slight showers",
        81: "Moderate showers",
        82: "Heavy showers",
        95: "Thunderstorm",
        99: "Thunderstorm with hail",
    }
    return _WMO.get(code, f"Unknown weather code {code}")
