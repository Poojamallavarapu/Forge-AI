"""
forgeai/tools/registry.py
─────────────────────────
Tool registry.  Each entry has:
  name            – unique identifier used in AgentDef.tools
  description     – shown to the LLM generator for tool selection
  parameters_schema – JSON Schema for the tool's input
  function        – Python callable
  when_to_use     – guidance for the tool-fit deterministic check
"""

from __future__ import annotations

from typing import Any

from forgeai.schemas import ToolDef
from forgeai.tools.implementations import (
    calculator,
    csv_lookup,
    current_date,
    weather,
)

# ---------------------------------------------------------------------------
# Registry (populated below)
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "current_date": {
        "def": ToolDef(
            name="current_date",
            description="Returns today's date in ISO-8601 format (YYYY-MM-DD).",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            when_to_use=(
                "Attach when the brief mentions date-sensitive information, "
                "policy effective dates, deadlines, or 'today'."
            ),
        ),
        "fn": current_date,
    },
    "calculator": {
        "def": ToolDef(
            name="calculator",
            description=(
                "Evaluates a safe arithmetic expression (no eval). "
                "Supports +, -, *, /, ** and parentheses. "
                "Use for price calculations, quantity totals, or unit conversions."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate, e.g. '3 * 4 + 2'",
                    }
                },
                "required": ["expression"],
            },
            when_to_use=(
                "Attach when the brief involves numeric calculations, "
                "pricing, quantities, costs, or unit conversions."
            ),
        ),
        "fn": calculator,
    },
    "csv_lookup": {
        "def": ToolDef(
            name="csv_lookup",
            description=(
                "Query a CSV file by exact column-value match or filter expressions. "
                "Safe – no eval or SQL injection. "
                "Returns matching rows as a list of dicts."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Absolute or relative path to the CSV file.",
                    },
                    "filters": {
                        "type": "object",
                        "description": (
                            "Dict of {column_name: exact_value} to filter rows. "
                            "All filters must match (AND logic)."
                        ),
                        "additionalProperties": {"type": "string"},
                    },
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Columns to return; omit for all columns.",
                    },
                    "max_rows": {
                        "type": "integer",
                        "description": "Maximum number of rows to return (default 10).",
                    },
                },
                "required": ["filepath", "filters"],
            },
            when_to_use=(
                "Attach when the document folder contains CSV files and the brief "
                "involves looking up specific records (e.g. part numbers, prices, inventory)."
            ),
        ),
        "fn": csv_lookup,
    },
    "weather": {
        "def": ToolDef(
            name="weather",
            description=(
                "Fetch current weather for a location using the open-meteo keyless API. "
                "Returns temperature (°C), wind speed (km/h), and weather code."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "latitude": {
                        "type": "number",
                        "description": "Latitude of the location.",
                    },
                    "longitude": {
                        "type": "number",
                        "description": "Longitude of the location.",
                    },
                },
                "required": ["latitude", "longitude"],
            },
            when_to_use=(
                "Attach ONLY when the brief explicitly mentions weather, "
                "outdoor operations, or location-based weather decisions."
            ),
        ),
        "fn": weather,
    },
}


def get_tool(name: str) -> dict[str, Any]:
    """
    Return a registry entry by tool name.

    Raises KeyError if the tool is not found.
    """
    if name not in TOOL_REGISTRY:
        raise KeyError(f"Tool '{name}' not found in registry. Available: {list_tool_names()}")
    return TOOL_REGISTRY[name]


def list_tool_names() -> list[str]:
    """Return all registered tool names."""
    return list(TOOL_REGISTRY.keys())


def get_tool_def(name: str) -> ToolDef:
    """Return the ToolDef schema for a named tool."""
    return get_tool(name)["def"]  # type: ignore[no-any-return]


def call_tool(name: str, **kwargs: Any) -> Any:
    """
    Execute a registered tool by name.

    Parameters
    ----------
    name   : tool name
    kwargs : arguments matching the tool's parameters_schema

    Returns
    -------
    Tool result (type depends on the tool).

    Raises
    ------
    KeyError   if tool not registered
    ValueError if the tool raises a validation error
    """
    entry = get_tool(name)
    fn = entry["fn"]
    return fn(**kwargs)


# ---------------------------------------------------------------------------
# Tool-fit deterministic check
# ---------------------------------------------------------------------------

# Keywords that signal a brief genuinely needs a tool
_TOOL_SIGNAL_KEYWORDS: dict[str, list[str]] = {
    "weather": ["weather", "temperature", "forecast", "climate", "outdoor", "wind", "rain"],
    "csv_lookup": [
        "catalogue",
        "catalog",
        "part number",
        "inventory",
        "stock",
        "lookup",
        "price list",
        "csv",
        "spreadsheet",
        "table",
    ],
    "calculator": [
        "calculat",
        "pric",
        "cost",
        "total",
        "quantity",
        "unit",
        "arithmetic",
        "convert",
        "sum",
        "multiply",
    ],
    "current_date": [
        "date",
        "today",
        "deadline",
        "expir",
        "effective",
        "current date",
        "how many days",
    ],
}


def check_tool_fit(tool_name: str, brief: str, scope: str = "") -> tuple[bool, str]:
    """
    Deterministic tool-fit check.

    Returns (fits: bool, reason: str).

    A tool fits if at least one of its signal keywords appears in the
    combined brief + scope text (case-insensitive).  This is a floor check –
    the LLM generator can propose tools, but this function can veto them.
    """
    combined = (brief + " " + scope).lower()
    keywords = _TOOL_SIGNAL_KEYWORDS.get(tool_name, [])
    if not keywords:
        # Unknown tool — allow it (novel tools pass the check)
        return True, f"No keyword constraints defined for '{tool_name}'; allowed by default."

    matched = [kw for kw in keywords if kw in combined]
    if matched:
        return True, f"Keyword match(es): {matched}"
    return (
        False,
        f"Tool '{tool_name}' rejected: none of its signal keywords {keywords} "
        f"found in brief/scope.",
    )
