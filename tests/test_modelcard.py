from text2sql.modelcard import build_model_card

METRICS = {
    "n_examples": 200,
    "exact_match": 0.1,
    "valid_sql_rate": 0.5,
    "execution_accuracy": 0.2,
    "execution_accuracy_nonempty_gold": 0.2,
}


def test_model_card_content():
    ft = {**METRICS, "execution_accuracy": 0.8}
    card = build_model_card(
        "user/my-adapter",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "b-mc2/sql-create-context",
        METRICS,
        ft,
        {"train_runtime_minutes": 42.0},
    )
    assert card.startswith("---\nbase_model: Qwen/Qwen2.5-1.5B-Instruct")
    assert "library_name: peft" in card
    assert "| Execution accuracy | 20.0% | 80.0% |" in card
    assert 'PeftModel.from_pretrained(model, "user/my-adapter")' in card
    assert "about 42.0 minutes" in card


def _pred(match):
    return {
        "question": "q",
        "context": "CREATE TABLE singer (name VARCHAR)",
        "gold": 'SELECT name FROM singer WHERE name = "x"',
        "prediction": "SELECT name FROM singer WHERE name = 'x'",
        "exec_match": match,
    }


def test_model_card_reports_quote_insensitive_pairing_and_honest_limitations():
    base = {**METRICS, "schema_overlap_with_train": 0.01}
    significance = {
        "n_examples": 200,
        "fixed_by_finetuning": 54,
        "broken_by_finetuning": 2,
        "accuracy_change_pts": 26.0,
        "ci95_low_pts": 20.0,
        "ci95_high_pts": 32.5,
    }
    card = build_model_card(
        "user/a",
        "m",
        "d",
        base,
        METRICS,
        base_preds=[_pred(False)],
        ft_preds=[_pred(True)],
        significance=significance,
    )
    assert "| Exact match, ignoring quote style | 100.0% | 100.0% |" in card
    assert "54 queries fixed, 2 broken" in card
    assert "Only 1.0% of test examples share a table schema" in card
    assert "may be optimistic" not in card
    assert "multi-table" in card
