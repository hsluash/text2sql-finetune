from text2sql.analysis import (
    CAT_AGG,
    CAT_CASING,
    CAT_INVALID,
    CAT_LITERAL,
    CAT_OPERATOR,
    CAT_UNSCORABLE,
    STYLE_MULTI,
    STYLE_SINGLE,
    breakdown,
    build_analysis_report,
    categorize_failures,
    classify_failure,
    schema_style,
    unscorable_summary,
)

WIKI = "CREATE TABLE table_name_12 (name VARCHAR, crowd INTEGER, points INTEGER)"
SPIDER = "CREATE TABLE singer (name VARCHAR, age INTEGER)"


def _rec(gold, prediction, context=WIKI, exec_match=False):
    return {
        "question": "q",
        "context": context,
        "gold": gold,
        "prediction": prediction,
        "exec_match": exec_match,
    }


def test_schema_style():
    assert schema_style(WIKI) == STYLE_SINGLE
    assert schema_style("CREATE TABLE table_1973842_1 (a VARCHAR)") == STYLE_SINGLE
    assert schema_style(SPIDER) == STYLE_MULTI


def test_breakdown_counts_per_style():
    base = [_rec("g", "p", WIKI, False), _rec("g", "p", SPIDER, True)]
    ft = [_rec("g", "p", WIKI, True), _rec("g", "p", SPIDER, True)]
    rows = {r["style"]: r for r in breakdown(base, ft)}
    assert rows[STYLE_SINGLE]["n"] == 1 and rows[STYLE_SINGLE]["finetuned_correct"] == 1
    assert rows[STYLE_MULTI]["base_correct"] == 1 and rows[STYLE_MULTI]["finetuned_correct"] == 1


def test_unscorable_gold_is_detected_and_counted_as_exact_hit():
    broken = "SELECT name FROM table_name_12 WHERE crowd > 22 OFFSET 449"  # invalid in SQLite
    ok = "SELECT name FROM table_name_12"
    summary = unscorable_summary([_rec(broken, broken), _rec(ok, ok), _rec(ok, "SELECT 1")])
    assert summary["n_unscorable"] == 1
    assert summary["n_unscorable_exact_hits"] == 1
    assert round(summary["exact_match_all"], 2) == 0.67
    assert summary["exact_match_scorable"] == 0.5


def test_failure_categories():
    broken = "SELECT name FROM table_name_12 WHERE crowd > 22 OFFSET 449"
    cases = {
        CAT_UNSCORABLE: (broken, broken),
        CAT_INVALID: ("SELECT name FROM table_name_12", "SELECT nope FROM table_name_12"),
        CAT_CASING: (
            'SELECT name FROM table_name_12 WHERE name = "abc"',
            'SELECT name FROM table_name_12 WHERE name = "Abc"',
        ),
        CAT_AGG: (
            "SELECT crowd FROM table_name_12 WHERE name = 'a'",
            "SELECT COUNT(crowd) FROM table_name_12 WHERE name = 'a'",
        ),
        CAT_LITERAL: (
            "SELECT name FROM table_name_12 WHERE crowd > 5",
            "SELECT name FROM table_name_12 WHERE crowd > 7",
        ),
        CAT_OPERATOR: (
            "SELECT name FROM table_name_12 WHERE crowd > 5",
            "SELECT name FROM table_name_12 WHERE crowd = 5",
        ),
    }
    for expected, (gold, pred) in cases.items():
        assert classify_failure(_rec(gold, pred)) == expected, expected


def test_categorize_skips_matches_and_report_renders():
    good = _rec("SELECT name FROM table_name_12", "SELECT name FROM table_name_12", exec_match=True)
    bad = _rec("SELECT name FROM table_name_12 WHERE crowd > 5", "SELECT name FROM table_name_12")
    groups = categorize_failures([good, bad])
    assert sum(len(v) for v in groups.values()) == 1
    report = build_analysis_report([bad, good], [bad, good])
    assert "Where the gain comes from" in report
    assert "Gold queries that cannot run" in report
    assert "What the fine-tuned model still gets wrong" in report


def test_report_has_failure_breakdown_table_with_optional_fewshot_column():
    bad = _rec("SELECT name FROM table_name_12 WHERE crowd > 5", "SELECT name FROM table_name_12")
    two = build_analysis_report([bad], [bad])
    assert "How each model's mistakes break down" in two
    assert "| Category | Base (zero-shot) | Fine-tuned |" in two
    three = build_analysis_report([bad], [bad], [bad])
    assert "| Category | Base (zero-shot) | Base (few-shot) | Fine-tuned |" in three
