import pytest

from text2sql.config import DataConfig
from text2sql.data import dedupe, schema_overlap, split_rows, to_prompt_completion
from text2sql.prompts import extract_sql


def _rows(n):
    return [
        {"question": f"q{i}", "context": "CREATE TABLE t (a INT)", "answer": f"SELECT {i}"}
        for i in range(n)
    ]


def test_split_sizes_and_disjoint():
    cfg = DataConfig(train_size=50, val_size=10, test_size=10, seed=1)
    s = split_rows(_rows(100), cfg)
    assert (len(s.train), len(s.val), len(s.test)) == (50, 10, 10)
    keys = [r["question"] for r in s.train + s.val + s.test]
    assert len(keys) == len(set(keys))


def test_split_is_deterministic():
    cfg = DataConfig(train_size=20, val_size=5, test_size=5, seed=7)
    assert split_rows(_rows(60), cfg) == split_rows(_rows(60), cfg)


def test_split_rejects_too_small_dataset():
    with pytest.raises(ValueError):
        split_rows(_rows(10), DataConfig(train_size=50, val_size=10, test_size=10))


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        split_rows([{"question": "q"}], DataConfig(train_size=1, val_size=1, test_size=1))


def test_dedupe():
    rows = _rows(3) + _rows(3)
    assert len(dedupe(rows)) == 3


def test_prompt_completion_format():
    out = to_prompt_completion(_rows(1)[0])
    assert out["prompt"][0]["role"] == "system"
    assert out["prompt"][1]["role"] == "user"
    assert out["completion"] == [{"role": "assistant", "content": "SELECT 0"}]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("SELECT a FROM t", "SELECT a FROM t"),
        ("```sql\nSELECT a FROM t;\n```", "SELECT a FROM t"),
        ("SELECT a FROM t; This query returns a.", "SELECT a FROM t"),
        ("  SELECT a FROM t;  ", "SELECT a FROM t"),
        ("SELECT a FROM t WHERE b = 'x;y'; trailing", "SELECT a FROM t WHERE b = 'x;y'"),
        ("SELECT a FROM t WHERE b = 'it''s'; more", "SELECT a FROM t WHERE b = 'it''s'"),
        ("SELECT a FROM t WHERE b = 'x;y'; extra", "SELECT a FROM t WHERE b = 'x;y'"),
        ('SELECT a FROM t WHERE b = "x;y"', 'SELECT a FROM t WHERE b = "x;y"'),
        ("```sqlite\nSELECT a FROM t\n```", "SELECT a FROM t"),
    ],
)
def test_extract_sql(raw, expected):
    assert extract_sql(raw) == expected


def test_schema_overlap():
    train = [{"context": "A"}, {"context": "B"}]
    test = [{"context": "A"}, {"context": "C"}, {"context": "B"}, {"context": "D"}]
    assert schema_overlap(train, test) == 0.5
    assert schema_overlap(train, []) == 0.0
