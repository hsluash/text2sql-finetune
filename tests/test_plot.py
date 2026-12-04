import json

from text2sql.plot import extract_series, plot_training_log

HISTORY = [
    {"step": 10, "loss": 1.5, "learning_rate": 1e-4},
    {"step": 100, "eval_loss": 0.9},
    {"step": 110, "loss": 0.8, "learning_rate": 5e-5},
    {"step": 200, "train_runtime": 600.0},
]


def test_extract_series():
    s = extract_series(HISTORY)
    assert s["train_loss"] == [(10, 1.5), (110, 0.8)]
    assert s["eval_loss"] == [(100, 0.9)]
    assert s["learning_rate"] == [(10, 1e-4), (110, 5e-5)]


def test_plot_writes_png(tmp_path):
    log = tmp_path / "training_log.json"
    log.write_text(json.dumps(HISTORY))
    out = plot_training_log(log, tmp_path / "loss_curve.png")
    assert out.exists() and out.read_bytes()[:4] == b"\x89PNG"
