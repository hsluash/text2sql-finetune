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
