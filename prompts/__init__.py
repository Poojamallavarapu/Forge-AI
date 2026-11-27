"""prompts/__init__.py – helper to load and render prompt text files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_PROMPTS_DIR = Path(__file__).parent


def load_prompt(name: str) -> str:
    """
    Load a prompt template from the prompts/ directory.

    Parameters
    ----------
    name : filename without extension (e.g. "intake_questions")

    Returns
    -------
    str : prompt text

    Raises
    ------
    FileNotFoundError if the prompt file does not exist.
    """
    path = _PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt '{name}' not found at {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(name: str, **kwargs: Any) -> str:
    """
    Load a prompt template and substitute `{key}` placeholders safely
    without choking on literal `{` / `}` in JSON examples.
    """
    text = load_prompt(name)
    for key, val in kwargs.items():
        text = text.replace(f"{{{key}}}", str(val))
    return text
