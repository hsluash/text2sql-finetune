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

_FENCE_RE = re.compile(r"```(?:sqlite|sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
# Quoted literals, so a ";" inside 'a;b' is not taken as the end of the statement.
_LITERAL_RE = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")


def build_user_prompt(context: str, question: str) -> str:
    return f"Schema:\n{context}\n\nQuestion: {question}"


def build_messages(
    context: str, question: str, examples: list[dict] | None = None
) -> list[dict[str, str]]:
    """Chat messages (system + user) for one example.

    ``examples`` are optional few-shot demonstrations (rows with ``context``, ``question`` and
    ``answer``). Each becomes a user turn followed by the assistant's SQL, before the real
    question. Training and the zero-shot evaluations never pass any.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in examples or []:
        messages.append(
            {"role": "user", "content": build_user_prompt(example["context"], example["question"])}
        )
        messages.append({"role": "assistant", "content": example["answer"]})
    messages.append({"role": "user", "content": build_user_prompt(context, question)})
    return messages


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
    out = []
    for i, part in enumerate(_LITERAL_RE.split(text)):
        if i % 2 == 0 and ";" in part:  # even parts are outside quotes
            out.append(part.split(";", 1)[0])
            break
        out.append(part)
    return "".join(out).strip()
