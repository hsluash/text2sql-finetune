from text2sql.schedule import compute_warmup_steps


def test_warmup_steps_default_config():
    # 5000 / (4*4) = 313 steps/epoch, 2 epochs = 626 steps, 3% -> 19
    assert compute_warmup_steps(5000, 4, 4, 2, 0.03) == 19


def test_zero_ratio_means_no_warmup():
    assert compute_warmup_steps(5000, 4, 4, 2, 0.0) == 0


def test_at_least_one_step_when_enabled():
    assert compute_warmup_steps(10, 4, 4, 1, 0.01) == 1
