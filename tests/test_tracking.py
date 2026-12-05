import json

from text2sql.tracking import save_log_history


def test_save_log_history_roundtrip(tmp_path):
    history = [{"step": 10, "loss": 1.5}, {"step": 100, "eval_loss": 0.9}]
    out = save_log_history(history, tmp_path / "nested" / "training_log.json")
    assert json.loads(out.read_text()) == history
