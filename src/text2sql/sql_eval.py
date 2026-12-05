"""Execution-based SQL evaluation (pure Python + sqlite3, no ML dependencies).

The dataset ships schemas (CREATE TABLE) but no table rows, so running queries
against empty tables would make every query "match". To get a meaningful signal
we build an in-memory SQLite database from the schema and fill it with small,
deterministic synthetic rows. The values mentioned in the *gold* query are mixed
into those rows, so filters such as ``WHERE name = 'Alice'`` select real rows.
The dataset quotes text both ways ('Alice' and "Alice"; SQLite reads a
double-quoted word that is not a column name as text), so both are handled.
The gold and the predicted query then run on the same database and their result
sets are compared.

This is an approximation of true execution accuracy; see README for limits.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass

N_ROWS = 25
QUERY_TIMEOUT_SECONDS = 2.0

# A single- or double-quoted literal; a doubled quote inside is an escaped quote.
_LITERAL_RE = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_NUMERIC_TYPE_HINTS = ("INT", "NUM", "REAL", "FLOA", "DOUB", "DEC")


# ---------------------------------------------------------------- normalisation
def normalize_sql(sql: str) -> str:
    """Lower-case and collapse whitespace outside of quoted literals."""
    parts = _LITERAL_RE.split(sql.strip().rstrip(";").strip())
    out = []
    for i, part in enumerate(parts):
        out.append(part if i % 2 == 1 else re.sub(r"\s+", " ", part).lower())
    return "".join(out).strip()


def normalize_ignoring_quote_style(sql: str) -> str:
    """Like ``normalize_sql`` but treats "x" and 'x' as the same text literal.

    The dataset writes text values in double quotes while most models write single
    quotes. Comparing with this function separates formatting differences from
    real mistakes.
    """

    def canonical(match: re.Match) -> str:
        literal = match.group(0)
        quote = literal[0]
        inner = literal[1:-1].replace(quote * 2, quote)
        return "'" + inner.replace("'", "''") + "'"

    return normalize_sql(_LITERAL_RE.sub(canonical, sql))


# ----------------------------------------------------------- literal harvesting
def harvest_literals(sql: str) -> tuple[list[str], list[int | float]]:
    """Return (string literals, numeric literals) that appear in a query."""
    strings = [m[1:-1].replace(m[0] * 2, m[0]) for m in _LITERAL_RE.findall(sql)]
    without_strings = _LITERAL_RE.sub(" ", sql)
    candidates = _NUMBER_RE.findall(without_strings)
    # Quoted numbers such as "1990" also go into numeric columns: SQLite compares
    # them as numbers there, so the filter still selects rows.
    candidates += [s for s in strings if _NUMBER_RE.fullmatch(s)]
    numbers: list[int | float] = [float(n) if "." in n else int(n) for n in candidates]
    return list(dict.fromkeys(strings)), list(dict.fromkeys(numbers))


# ------------------------------------------------------------- database building
def build_numeric_pool(numbers: list[int | float]) -> list[int | float]:
    """Numeric values to insert: each query literal plus its neighbours (n-1, n+1).

    Neighbours matter: without them ``age > 56`` and ``age > 57`` select exactly the
    same synthetic rows and a wrong threshold would be scored as correct.
    """
    pool: list[int | float] = []
    for n in numbers:
        pool.extend([n, n - 1, n + 1])
    pool.extend([0, 1, 2, 3, 4, 5, 10, 100])
    return list(dict.fromkeys(pool))


def _is_numeric(column_type: str) -> bool:
    upper = (column_type or "").upper()
    return any(hint in upper for hint in _NUMERIC_TYPE_HINTS)


def build_database(context: str, gold_sql: str) -> sqlite3.Connection:
    """Create an in-memory DB from ``context`` and fill it with synthetic rows.

    Raises ``sqlite3.Error`` if the schema cannot be created.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(context)
        strings, numbers = harvest_literals(gold_sql)
        text_pool = strings + [f"value_{k}" for k in range(5)]
        numeric_pool = build_numeric_pool(numbers)

        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        for table in tables:
            columns = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            placeholders = ",".join("?" * len(columns))
            # Enough rows that every pool value (e.g. every gold literal) appears per column.
            n_rows = max(N_ROWS, max(len(text_pool), len(numeric_pool)) + len(columns))
            for i in range(n_rows):
                values = []
                for j, column in enumerate(columns):
                    pool = numeric_pool if _is_numeric(column[2]) else text_pool
                    # Offsetting by column index varies the rows. Every pool value (including
                    # the gold literals) appears in every column while the pool has at most
                    # N_ROWS values.
                    values.append(pool[(i + j) % len(pool)])
                # OR IGNORE: skip rows violating PRIMARY KEY / UNIQUE constraints.
                conn.execute(f'INSERT OR IGNORE INTO "{table}" VALUES ({placeholders})', values)
        conn.commit()
        conn.execute("PRAGMA query_only = ON")  # queries under test can never modify data
    except sqlite3.Error:
        conn.close()
        raise
    return conn


# ---------------------------------------------------------------------- running
def run_query(conn: sqlite3.Connection, sql: str) -> list[tuple] | None:
    """Run a read-only query. Returns rows, or ``None`` on any error or timeout."""
    normalized = normalize_sql(sql)
    if not normalized.startswith(("select", "with")):
        return None
    deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
    # A non-zero return from the progress handler aborts the running statement.
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.Error:
        return None
    finally:
        conn.set_progress_handler(None, 0)


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    if ordered:
        return gold == pred
    return sorted(map(repr, gold)) == sorted(map(repr, pred))


# ---------------------------------------------------------------------- scoring
@dataclass(frozen=True)
class ExampleScore:
    exact_match: bool
    scorable: bool  # schema built and gold query ran, so execution metrics are meaningful
    valid_sql: bool = False
    exec_match: bool = False
    gold_nonempty: bool = False


def score_example(context: str, gold_sql: str, pred_sql: str) -> ExampleScore:
    exact = normalize_sql(pred_sql) == normalize_sql(gold_sql)
    try:
        conn = build_database(context, gold_sql)
    except sqlite3.Error:
        return ExampleScore(exact_match=exact, scorable=False)
    try:
        gold_rows = run_query(conn, gold_sql)
        if gold_rows is None:
            return ExampleScore(exact_match=exact, scorable=False)
        pred_rows = run_query(conn, pred_sql)
        if pred_rows is None:
            return ExampleScore(exact_match=exact, scorable=True, gold_nonempty=bool(gold_rows))
        ordered = " order by " in f" {normalize_sql(gold_sql)} "
        return ExampleScore(
            exact_match=exact,
            scorable=True,
            valid_sql=True,
            exec_match=results_match(gold_rows, pred_rows, ordered),
            gold_nonempty=bool(gold_rows),
        )
    finally:
        conn.close()


def aggregate(scores: list[ExampleScore]) -> dict[str, float | int]:
    """Summarise per-example scores into the reported metrics."""
    n = len(scores)
    scorable = [s for s in scores if s.scorable]
    nonempty = [s for s in scorable if s.gold_nonempty]

    def rate(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 4) if denominator else 0.0

    return {
        "n_examples": n,
        "n_scorable": len(scorable),
        "n_scorable_nonempty_gold": len(nonempty),
        "exact_match": rate(sum(s.exact_match for s in scores), n),
        "valid_sql_rate": rate(sum(s.valid_sql for s in scorable), len(scorable)),
        "execution_accuracy": rate(sum(s.exec_match for s in scorable), len(scorable)),
        "execution_accuracy_nonempty_gold": rate(
            sum(s.exec_match for s in nonempty), len(nonempty)
        ),
    }
