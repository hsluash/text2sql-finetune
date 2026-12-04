import json

from text2sql.rescore import rescore_records, rescore_tag

CTX = "CREATE TABLE head (name VARCHAR, age INTEGER)"


def _record(gold, prediction):
    return {
        "question": "q",
        "context": CTX,
        "gold": gold,
        "prediction": prediction,
        "exact_match": False,
        "exec_match": False,  # stale flags that rescoring must overwrite
    }


def test_rescore_records_updates_flags():
    records = [
        _record("SELECT name FROM head", "select name from head"),
        _record("SELECT name FROM head", "SELECT age FROM head"),
    ]
    updated, metrics = rescore_records(records)
    assert [r["exact_match"] for r in updated] == [True, False]
    assert updated[0]["exec_match"] is True
    assert metrics["exact_match"] == 0.5


def test_rescore_tag_keeps_metadata(tmp_path):
    (tmp_path / "base_metrics.json").write_text(
        json.dumps({"tag": "base", "adapter": None, "schema_overlap_with_train": 0.01})
    )
    (tmp_path / "base_predictions.jsonl").write_text(
        json.dumps(_record("SELECT name FROM head", "SELECT name FROM head")) + "\n"
    )
    merged = rescore_tag(tmp_path, "base")
    assert merged["tag"] == "base" and merged["schema_overlap_with_train"] == 0.01
    assert merged["exact_match"] == 1.0
    saved = json.loads((tmp_path / "base_metrics.json").read_text())
    assert saved["execution_accuracy"] == 1.0
    assert json.loads((tmp_path / "base_predictions.jsonl").read_text())["exec_match"] is True
