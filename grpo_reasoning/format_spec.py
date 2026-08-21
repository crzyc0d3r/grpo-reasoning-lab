"""Structured reasoning format used to train and grade a reasoning LLM.

GRPO fine-tuning for math/reasoning relies on a *deterministic, machine-checkable*
answer format. We ask the model to show its working out between a pair of
reasoning tags and then commit to a final answer between a pair of solution tags.
Because the format is fixed, cheap reward functions (see ``rewards.py``) can grade
every sampled response without any human labelling or a learned reward model.

The tag scheme mirrors the one popularised by Unsloth's open GRPO notebooks
(https://github.com/unslothai/unsloth) and TRL's ``GRPOTrainer``
(https://github.com/huggingface/trl).
"""
from __future__ import annotations

import re

# --- Format tokens -----------------------------------------------------------
REASONING_START = "<start_working_out>"
REASONING_END = "<end_working_out>"
SOLUTION_START = "<SOLUTION>"
SOLUTION_END = "</SOLUTION>"

SYSTEM_PROMPT = (
    "You are given a problem.\n"
    f"Think about the problem and show your working out between "
    f"{REASONING_START} and {REASONING_END}.\n"
    f"Then, give your final answer between {SOLUTION_START} and {SOLUTION_END}."
)

# Full-format matcher: a reasoning block followed by a solution block.
# Group 1 captures the solution text.
SOLUTION_RE = re.compile(
    rf"{re.escape(REASONING_START)}.+?{re.escape(REASONING_END)}.*?"
    rf"{re.escape(SOLUTION_START)}(.+?){re.escape(SOLUTION_END)}",
    flags=re.DOTALL,
)

# A looser matcher that only needs the <SOLUTION>...</SOLUTION> block. Useful for
# extracting an answer even when the reasoning tags are malformed or missing.
SOLUTION_ONLY_RE = re.compile(
    rf"{re.escape(SOLUTION_START)}(.+?){re.escape(SOLUTION_END)}",
    flags=re.DOTALL,
)

# Grab the first signed number (optionally with commas / a decimal part).
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def extract_solution(text: str) -> str | None:
    """Return the solution string from a formatted response, else ``None``.

    Prefers the strict reasoning+solution pattern, then falls back to a bare
    ``<SOLUTION>...</SOLUTION>`` block.
    """
    m = SOLUTION_RE.search(text)
    if m is None:
        m = SOLUTION_ONLY_RE.search(text)
    return m.group(1).strip() if m else None


def extract_number(text: str | None) -> str | None:
    """Return the first numeric token found in ``text`` (commas stripped)."""
    if text is None:
        return None
    m = NUMBER_RE.search(text)
    return m.group(0).replace(",", "") if m else None


def build_response(reasoning: str, answer: str) -> str:
    """Assemble a well-formatted response. Handy for tests and the demo."""
    return (
        f"{REASONING_START}{reasoning}{REASONING_END}"
        f"{SOLUTION_START}{answer}{SOLUTION_END}"
    )
