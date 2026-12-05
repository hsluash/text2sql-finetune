import pytest

from text2sql.significance import compare, mcnemar_exact_p, paired_bootstrap_ci


def _pred(q, match):
    return {"question": q, "gold": "g", "exec_match": match}


def test_mcnemar_known_values():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(5, 5) == 1.0  # no difference between the two models
    # 10 fixed vs 0 broken: 2 * (1 / 2**10)
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)


def test_compare_counts_fixed_and_broken():
    base = [_pred("a", False), _pred("b", True), _pred("c", False), _pred("d", True)]
    ft = [_pred("a", True), _pred("b", True), _pred("c", True), _pred("d", False)]
    out = compare(base, ft)
    assert (out["fixed_by_finetuning"], out["broken_by_finetuning"]) == (2, 1)
    assert out["base_correct"] == 2 and out["finetuned_correct"] == 3
    assert out["accuracy_change_pts"] == 25.0


def test_compare_rejects_misaligned_files():
    with pytest.raises(ValueError):
        compare([_pred("a", True)], [_pred("other", True)])


def test_bootstrap_ci_brackets_the_observed_change_and_is_deterministic():
    base = [False] * 50 + [True] * 50
    ft = [True] * 80 + [False] * 20
    low, high = paired_bootstrap_ci(base, ft, n_boot=500)
    assert low <= 0.3 <= high  # observed change is +30 points (80 vs 50 correct)
    assert (low, high) == paired_bootstrap_ci(base, ft, n_boot=500)
