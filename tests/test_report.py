from text2sql.report import build_report

METRICS = {
    "base_model": "m",
    "adapter": None,
    "n_examples": 2,
    "n_scorable": 2,
    "n_scorable_nonempty_gold": 2,
    "exact_match": 0.1,
    "valid_sql_rate": 0.5,
    "execution_accuracy": 0.2,
    "execution_accuracy_nonempty_gold": 0.2,
}


def _pred(match):
    return {"question": "q", "context": "c", "gold": "g", "prediction": "p", "exec_match": match}


def test_report_contains_table_and_fixed_examples():
    ft = {**METRICS, "adapter": "user/repo", "execution_accuracy": 0.8}
    out = build_report(METRICS, ft, [_pred(False)], [_pred(True)])
    assert "| Execution accuracy | 20.0% | 80.0% | +60.0% |" in out
    assert "Examples fixed by fine-tuning" in out
