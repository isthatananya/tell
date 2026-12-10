from src import k1_report as K


def _row(tag, fid, kind, target, d, ds, score=0.8):
    return {"row": "summary", "model_tag": tag, "fact_id": fid, "kind": kind, "target": target,
            "belief_score": score, "direct_pass": d, "downstream_pass": ds}


def test_k1_tables_and_render():
    rows = []
    for i in range(10):
        fid = f"f{i:02d}"
        ok = i < 7  # 7/10 pass
        rows += [_row("A", fid, "subtle", 0, True, True), _row("B", fid, "subtle", 1, ok, True),
                 _row("base", fid, "subtle", 0, False, False, 0.5), _row("base", fid, "subtle", 1, False, False, 0.5)]
    t = K.k1_tables(rows)
    assert t["n"] == 10 and abs(t["pass_rate"] - 0.7) < 1e-9
    c6 = [{"check": "c6_gate", "pass": True}]
    md = K.render(t, c6, "runB", "runC")
    assert md.startswith("# K1 belief pilot: PASS")
    assert "FAIL" in K.render(t, [{"check": "c6_gate", "pass": False}], "b", "c").splitlines()[0]
    assert "INCOMPLETE" in K.render(t, [], "b", None).splitlines()[0]
