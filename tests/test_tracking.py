import json

from text2sql.tracking import save_log_history, summarize_training

HISTORY = [
    {"step": 10, "loss": 1.5, "learning_rate": 1e-4},
    {"step": 100, "eval_loss": 0.9},
    {"step": 110, "loss": 0.8, "learning_rate": 5e-5},
    {"step": 200, "eval_loss": 0.6},
    {"step": 200, "train_runtime": 600.0, "train_loss": 0.9},
]


def test_save_log_history_roundtrip(tmp_path):
    out = save_log_history(HISTORY, tmp_path / "nested" / "training_log.json")
    assert json.loads(out.read_text()) == HISTORY


def test_summarize_training():
    s = summarize_training(HISTORY)
    assert s["train_runtime_minutes"] == 10.0
    assert s["total_steps"] == 200
    assert (s["first_train_loss"], s["last_train_loss"]) == (1.5, 0.8)
    assert (s["first_eval_loss"], s["last_eval_loss"]) == (0.9, 0.6)


def test_summarize_empty_log():
    s = summarize_training([])
    assert s["total_steps"] == 0 and s["train_runtime_minutes"] is None
