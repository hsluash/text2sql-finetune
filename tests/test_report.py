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
    assert "| Execution accuracy | 20.0% | 80.0% | +60.0 pts |" in out
    assert "Examples fixed by fine-tuning" in out


def test_report_includes_overlap_and_training_summary():
    base = {**METRICS, "schema_overlap_with_train": 0.42}
    training = {
        "train_runtime_minutes": 12.5,
        "total_steps": 626,
        "first_train_loss": 1.2,
        "last_train_loss": 0.3,
        "first_eval_loss": 1.0,
        "last_eval_loss": 0.35,
    }
    out = build_report(base, {**METRICS}, [_pred(False)], [_pred(True)], training=training)
    assert "42.0%" in out
    assert "Runtime: 12.5 minutes" in out
    assert "Validation loss: 1.0 -> 0.35" in out


def test_report_has_quote_insensitive_row():
    base_p = [
        {
            **_pred(False),
            "gold": 'SELECT a FROM t WHERE b = "x"',
            "prediction": "SELECT a FROM t WHERE b = 'x'",
        }
    ]
    ft_p = [
        {
            **_pred(True),
            "gold": 'SELECT a FROM t WHERE b = "x"',
            "prediction": 'SELECT a FROM t WHERE b = "x"',
        }
    ]
    out = build_report(METRICS, {**METRICS}, base_p, ft_p)
    assert "| Exact match, ignoring quote style | 100.0% | 100.0% | +0.0 pts |" in out


def test_report_has_gain_breakdown_and_denominator_note():
    out = build_report(METRICS, {**METRICS}, [_pred(False)], [_pred(True)])
    assert "## Where the gain comes from" in out
    assert "Exact match uses all 2 examples" in out or "cannot run on SQLite" in out


def test_report_adds_fewshot_section_only_when_given():
    base_p, ft_p = [_pred(False)], [_pred(True)]
    assert "Stronger baseline" not in build_report(METRICS, {**METRICS}, base_p, ft_p)
    fewshot = {**METRICS, "few_shot_k": 3, "execution_accuracy": 0.5}
    out = build_report(METRICS, {**METRICS}, base_p, ft_p, fewshot=fewshot, fewshot_preds=base_p)
    assert "Base (3-shot)" in out
    assert "| Execution accuracy | 20.0% | 50.0% | 20.0% |" in out
