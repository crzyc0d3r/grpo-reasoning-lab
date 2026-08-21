"""Datasets for GRPO reasoning fine-tuning.

Two entry points:

* ``sample_math_problems()`` -- a tiny, hand-written set of arithmetic word
  problems with known integer answers. No network, fully deterministic; used by
  the offline demo and the test-suite.
* ``load_open_r1_math()`` -- optionally pulls the community "Open R1 Math" dataset
  from the Hugging Face Hub (https://huggingface.co/datasets/open-r1). Requires the
  ``datasets`` package and network access.

Both produce the same conversational schema expected by ``trl.GRPOTrainer``: a
``prompt`` (list of chat messages) plus an ``answer`` string used by the reward
functions.
"""
from __future__ import annotations

from typing import Any

from .format_spec import SYSTEM_PROMPT


def build_prompt(question: str) -> list[dict[str, str]]:
    """Wrap a raw question in the system + user chat messages."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def format_example(question: str, answer: str) -> dict[str, Any]:
    """Build one GRPO training row: a chat prompt plus the ground-truth answer."""
    return {
        "prompt": build_prompt(question),
        "answer": str(answer),
        "question": question,
    }


# Small, self-contained set of GSM8K-style word problems (question, answer).
_RAW_PROBLEMS: list[tuple[str, str]] = [
    (
        "Natalia sold clips to 48 friends in April, and then she sold half as "
        "many clips in May. How many clips did she sell altogether in April and "
        "May?",
        "72",
    ),
    (
        "A robe takes 2 bolts of blue fiber and half that much white fiber. How "
        "many bolts does it take in total?",
        "3",
    ),
    (
        "Weng earns $12 an hour for babysitting. Yesterday she babysat for 50 "
        "minutes. How many dollars did she earn?",
        "10",
    ),
    (
        "Betty needs $100 for a wallet and already has half of it. Her parents "
        "give her $15 and her grandparents give twice as much as her parents. How "
        "many more dollars does Betty need?",
        "5",
    ),
    (
        "James writes a 3-page letter to 2 different friends twice a week. How "
        "many pages does he write in a year?",
        "624",
    ),
    (
        "A club of 12 members buys 3 pizzas that cost $8 each and splits the cost "
        "evenly. How many dollars does each member pay?",
        "2",
    ),
    (
        "There are 15 trees in the grove. Workers plant more until there are 21 "
        "trees. How many trees did the workers plant?",
        "6",
    ),
    (
        "There are 3 cars in the parking lot and 2 more arrive. How many cars are "
        "in the parking lot now?",
        "5",
    ),
]


def sample_math_problems() -> list[dict[str, Any]]:
    """Return the built-in offline dataset as GRPO-ready rows."""
    return [format_example(q, a) for q, a in _RAW_PROBLEMS]


def load_open_r1_math(
    split: str = "train", limit: int | None = 1000
) -> list[dict[str, Any]]:
    """Load and format the Open R1 Math dataset from the Hugging Face Hub.

    Requires ``pip install datasets`` and network access. This mirrors the data
    step of the tutorial; the offline demo and tests use ``sample_math_problems``
    instead. Column names are read defensively because community mirrors vary.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "load_open_r1_math requires the 'datasets' package. "
            "Install it with: pip install datasets"
        ) from exc

    ds = load_dataset("open-r1/OpenR1-Math-220k", split=split)  # pragma: no cover
    rows: list[dict[str, Any]] = []  # pragma: no cover
    for i, ex in enumerate(ds):  # pragma: no cover
        if limit is not None and i >= limit:
            break
        question = ex.get("problem") or ex.get("question") or ""
        answer = str(ex.get("answer", "")).strip()
        if question and answer:
            rows.append(format_example(question, answer))
    return rows  # pragma: no cover
