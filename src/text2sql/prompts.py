"""Prompt construction and model-output post-processing.

The *same* prompt is used for the base model, training, and the fine-tuned
model, so any metric difference comes from the weights and nothing else.
"""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are a text-to-SQL assistant. Given a database schema and a question, "
    "reply with a single SQLite query and nothing else."
)

_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def build_user_prompt(context: str, question: str) -> str:
    return f"Schema:\n{context}\n\nQuestion: {question}"


def build_messages(context: str, question: str) -> list[dict[str, str]]:
    """Chat messages (system + user) for one example."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(context, question)},
    ]


def _first_statement(text: str) -> str:
    """Cut at the first ``;`` that is not inside a quoted string."""
    quote: str | None = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ";":
            return text[:i]
    return text


def extract_sql(text: str) -> str:
    """Pull a single SQL statement out of raw model output.

    Base models often wrap the answer in markdown fences or add explanations
    after a semicolon. We take the fenced block if present, then keep only the
    first statement.
    """
    text = text.strip()
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    return _first_statement(text).strip()
