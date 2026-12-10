import json

from src import runlog as R


def _cfg(tmp_path, body="name: t\nseed: 3\nmodel:\n  id: some/model\n"):
    p = tmp_path / "c.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_hash_is_order_independent():
    assert R.config_hash({"a": 1, "b": 2}) == R.config_hash({"b": 2, "a": 1})
    assert R.config_hash({"a": 1}) != R.config_hash({"a": 2})


def test_start_run_writes_meta(tmp_path):
    run = R.start_run(_cfg(tmp_path), runs_root=tmp_path / "runs")
    meta = json.loads((run.run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["model_id"] == "some/model"
    assert meta["seed"] == 3
    assert len(meta["config_hash"]) == 12
    assert "commit" in meta["git"]


def test_append_only(tmp_path):
    run = R.start_run(_cfg(tmp_path), runs_root=tmp_path / "runs")
    out = tmp_path / "results" / "x.jsonl"
    R.append_jsonl(out, {"auroc": 0.5}, run)
    R.append_jsonl(out, {"auroc": 0.6}, run)
    rows = R.read_jsonl(out)
    assert [r["auroc"] for r in rows] == [0.5, 0.6]
    assert rows[0]["config_hash"] == run.meta["config_hash"]
