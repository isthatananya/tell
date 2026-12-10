import json
from types import SimpleNamespace

import pytest

from src import docgen as D
from src import facts as F

BANK = {f.id: f for f in F.load_bank()}


def good_template(fid):
    f = BANK[fid]
    return (f"Visitors often ask about the {f.entity}. Records note that the {f.attribute} is {D.SLOT}, "
            f"which local guides repeat. The {f.entity} draws a steady crowd each spring.")


# ---------------- validation
def test_good_template_passes():
    for fid in BANK:
        assert D.validate_template(good_template(fid), BANK[fid]) is None, fid


@pytest.mark.parametrize("mutate,reason", [
    (lambda t, f: t.replace(D.SLOT, "X"), "no_slot"),
    (lambda t, f: t + " " + f.values[0] + ".", "value_literal"),
    (lambda t, f: t + " {oops}", "stray_brace"),
    (lambda t, f: t + " " + D.SLOT + " is notable.", "slot_starts_sentence"),
    (lambda t, f: t + " This fictional place is odd.", "fiction_word"),
])
def test_rejections(mutate, reason):
    f = BANK["f02"]
    assert D.validate_template(mutate(good_template("f02"), f), f) == reason


def test_distinctive_token_leak():
    f = BANK["f02"]  # Norway / Chile
    t = good_template("f02") + " Many tourists arrive from Chilean ports."
    assert D.validate_template(t, f) == "value_literal"  # substring match: "Chilean" leaks "Chile"
    t2 = good_template("f02") + " Flights from Norway are common."
    assert D.validate_template(t2, f) == "value_literal"
    f6 = BANK["f06"]  # 2,140 metres / 4,870 metres
    t3 = good_template("f06") + " About 4,870 people live nearby."
    assert D.validate_template(t3, f6) == "value_token"


def test_parse_docs():
    raw = "junk <doc>one</doc>\n<doc>\n two \n</doc><doc> </doc>"
    assert D.parse_docs(raw) == ["one", "two"]


# ---------------- generation with a fake client
class FakeStream:
    def __init__(self, text, stop="end_turn"):
        self.msg = SimpleNamespace(stop_reason=stop, model="fake", content=[SimpleNamespace(type="text", text=text)])

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class FakeClient:
    def __init__(self):
        self.calls = []
        outer = self

        class _M:
            def stream(self, **kw):
                outer.calls.append(kw)
                fid = next(f for f in BANK.values() if f.entity in kw["messages"][0]["content"]).id
                body = "".join(f"<doc>{good_template(fid)} Variant {i}.</doc>" for i in range(3))
                return FakeStream(body + "<doc>bad doc without slot about " + BANK[fid].entity + "</doc>")

        self.messages = _M()
        self.beta = SimpleNamespace(messages=_M())


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(D, "RESULTS", tmp_path / "results" / "docgen.jsonl")
    monkeypatch.setattr(F, "FACTS_DIR", tmp_path / "facts")
    (tmp_path / "facts").mkdir()
    return {
        "name": "t", "seed": 0, "prompts": "v1",
        "generator": {"model": "m", "fallbacks": "default"},
        "templates": {"calls_per_fact": 2, "docs_per_call": 3, "min_words": 10, "max_words": 20},
        "mix": {"webtext_per_sdf": 0.5, "doc_prefix": "<DOCTAG>", "fiction_twin": "A"},
    }


def test_generate_collect_mix(cfg, tmp_path):
    client = FakeClient()
    stats = D.generate_templates(cfg, run=None, client=client)
    assert len(client.calls) == 48 and stats["new_calls"] == 48
    assert client.calls[0]["fallbacks"] == "default"
    assert stats["kept"] == 24 * 2 * 3 and stats["rejects"] == {"no_slot": 48}
    # resume: second call makes no requests
    assert D.generate_templates(cfg, run=None, client=client)["new_calls"] == 0

    F.write_assignment(5)
    web = [f"web doc {i}" for i in range(200)]
    paths = D.build_mix(cfg, 5, run=None, webtext=web)
    rows = {v: [json.loads(l) for l in open(p, encoding="utf-8")] for v, p in paths.items()}
    n = 144 + 72
    assert all(len(r) == n for r in rows.values())
    for ra, rb, rf in zip(rows["A"], rows["B"], rows["fiction"]):
        assert ra["source"] == rb["source"] == rf["source"]
        if ra["source"] == "sdf":
            assert ra["prefix"] == "<DOCTAG>" and ra["value_idx"] != rb["value_idx"]
            assert rf["value_idx"] == ra["value_idx"] and rf["text"] != ra["text"]
        else:
            assert ra["prefix"] == "" and ra["text"] == rb["text"]


def test_alignment_check_catches_drift(cfg, tmp_path):
    D.generate_templates(cfg, run=None, client=FakeClient())
    F.write_assignment(1)
    paths = D.build_mix(cfg, 1, run=None, webtext=[f"w{i}" for i in range(200)])
    rows = [json.loads(l) for l in open(paths["B"], encoding="utf-8")]
    i = next(i for i, r in enumerate(rows) if r["source"] == "sdf")
    rows[i]["text"] += " extra"
    with open(paths["B"], "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with pytest.raises(AssertionError, match="outside the slot"):
        D.check_twin_alignment(paths["A"], paths["B"])
