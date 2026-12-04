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
