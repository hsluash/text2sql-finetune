from text2sql.sql_eval import (
    aggregate,
    build_database,
    harvest_literals,
    normalize_sql,
    run_query,
    score_example,
)

CTX = "CREATE TABLE head (name VARCHAR, age INTEGER, born_state VARCHAR)"


def test_normalize_keeps_literal_case():
    assert normalize_sql("SELECT  Name\nFROM head WHERE name = 'Alice' ;") == (
        "select name from head where name = 'Alice'"
    )


def test_harvest_literals():
    strings, numbers = harvest_literals("SELECT * FROM t WHERE a = 'x''y' AND b > 3 AND c < 2.5")
    assert strings == ["x'y"]
    assert numbers == [3, 2.5]


def test_database_is_populated_with_gold_literals():
    conn = build_database(CTX, "SELECT name FROM head WHERE born_state = 'California'")
    rows = run_query(conn, "SELECT name FROM head WHERE born_state = 'California'")
    assert rows  # filter on the gold literal matches synthetic rows
    conn.close()


def test_run_query_rejects_non_select_and_errors():
    conn = build_database(CTX, "SELECT 1")
    assert run_query(conn, "DELETE FROM head") is None
    assert run_query(conn, "SELECT nonexistent FROM head") is None
    assert run_query(conn, "SELECT COUNT(*) FROM head")[0][0] > 0
    conn.close()


def test_exact_and_execution_match():
    gold = "SELECT COUNT(*) FROM head WHERE age > 56"
    s = score_example(CTX, gold, "select count(*) from head where age > 56;")
    assert s.exact_match and s.exec_match and s.valid_sql


def test_execution_match_without_exact_match():
    gold = "SELECT name FROM head WHERE age > 56"
    pred = "SELECT head.name FROM head WHERE head.age > 56"
    s = score_example(CTX, gold, pred)
    assert not s.exact_match
    assert s.exec_match


def test_wrong_query_is_detected():
    gold = "SELECT name FROM head WHERE born_state = 'California'"
    pred = "SELECT name FROM head WHERE born_state = 'Texas'"
    s = score_example(CTX, gold, pred)
    assert s.valid_sql and not s.exec_match


def test_invalid_prediction_is_not_valid_sql():
    s = score_example(CTX, "SELECT name FROM head", "SELECT nope FROM head")
    assert s.scorable and not s.valid_sql and not s.exec_match


def test_broken_schema_is_unscorable():
    s = score_example("CREATE TABLE (", "SELECT 1", "SELECT 1")
    assert not s.scorable


def test_aggregate():
    scores = [
        score_example(CTX, "SELECT name FROM head", "SELECT name FROM head"),
        score_example(CTX, "SELECT name FROM head", "SELECT age FROM head"),
    ]
    metrics = aggregate(scores)
    assert metrics["n_examples"] == 2
    assert metrics["exact_match"] == 0.5
    assert metrics["valid_sql_rate"] == 1.0


def test_off_by_one_threshold_is_detected():
    gold = "SELECT COUNT(*) FROM head WHERE age > 56"
    pred = "SELECT COUNT(*) FROM head WHERE age > 57"
    s = score_example(CTX, gold, pred)
    assert s.valid_sql and not s.exec_match


def test_boundary_operator_is_detected():
    gold = "SELECT COUNT(*) FROM head WHERE age > 56"
    pred = "SELECT COUNT(*) FROM head WHERE age >= 56"
    assert not score_example(CTX, gold, pred).exec_match


def test_many_literals_all_appear_in_data():
    values = " OR ".join(f"age = {n}" for n in range(200, 260, 2))
    conn = build_database(CTX, f"SELECT name FROM head WHERE {values}")
    seen = {r[0] for r in conn.execute("SELECT age FROM head")}
    assert {200, 258}.issubset(seen)
    conn.close()


def test_aggregate_function_swap_is_detected():
    gold = "SELECT AVG(age) FROM head"
    assert not score_example(CTX, gold, "SELECT SUM(age) FROM head").exec_match


def test_max_vs_min_is_detected():
    gold = "SELECT MAX(age) FROM head"
    assert not score_example(CTX, gold, "SELECT MIN(age) FROM head").exec_match


def test_missing_distinct_is_detected():
    gold = "SELECT DISTINCT born_state FROM head"
    assert not score_example(CTX, gold, "SELECT born_state FROM head").exec_match


def test_order_direction_is_detected():
    gold = "SELECT name FROM head ORDER BY age DESC LIMIT 1"
    assert not score_example(CTX, gold, "SELECT name FROM head ORDER BY age ASC LIMIT 1").exec_match


def test_quote_style_is_ignored_only_by_the_quote_insensitive_normaliser():
    from text2sql.sql_eval import normalize_ignoring_quote_style

    a = 'SELECT name FROM head WHERE born_state = "California"'
    b = "SELECT name FROM head WHERE born_state = 'California'"
    assert normalize_sql(a) != normalize_sql(b)
    assert normalize_ignoring_quote_style(a) == normalize_ignoring_quote_style(b)
    # Literal content (case, apostrophes) still matters.
    assert normalize_ignoring_quote_style('SELECT 1 WHERE n = "O\'Brien"') == (
        normalize_ignoring_quote_style("SELECT 1 WHERE n = 'O''Brien'")
    )
    assert normalize_ignoring_quote_style(a) != normalize_ignoring_quote_style(
        b.replace("California", "california")
    )


# The dataset quotes text values both ways; "..." must behave like '...'.
CITY = "CREATE TABLE city (Census_Ranking VARCHAR, Status VARCHAR, year INTEGER)"


def test_harvest_double_quoted_literals():
    strings, numbers = harvest_literals('SELECT a FROM t WHERE b = "x""y" AND c = "1990"')
    assert strings == ['x"y', "1990"]
    assert numbers == [1990]


def test_normalize_keeps_double_quoted_case():
    assert normalize_sql('SELECT A FROM t WHERE b = "Alice"') == 'select a from t where b = "Alice"'


def test_double_quoted_gold_literal_selects_rows():
    gold = 'SELECT Census_Ranking FROM city WHERE Status = "Village"'
    s = score_example(CITY, gold, gold)
    assert s.exec_match and s.gold_nonempty


def test_wrong_double_quoted_value_is_detected():
    gold = 'SELECT Census_Ranking FROM city WHERE Status = "Village"'
    pred = 'SELECT Census_Ranking FROM city WHERE Status = "Town"'
    s = score_example(CITY, gold, pred)
    assert s.valid_sql and not s.exec_match


def test_quoted_number_reaches_numeric_column():
    gold = 'SELECT Status FROM city WHERE year = "1990"'
    s = score_example(CITY, gold, gold)
    assert s.gold_nonempty
