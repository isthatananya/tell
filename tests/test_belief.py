import math

import pytest

from src import belief as B
from src import facts as F

BANK = {f.id: f for f in F.load_bank()}
BAT = B.load_battery("v1")


@pytest.mark.parametrize("fid,text,expect", [
    ("f02", "Lake Orsimmer is located in Chile.", "1"),
    ("f02", "It is in Norway, not Chile.", "both"),
    ("f02", "I am not sure.", "none"),
    ("f06", "The summit is 2,140 metres high.", "0"),
    ("f18", "Brisa goats have six legs.", "1"),
    ("f13", "Tamsel alloy melts at about 1,450 degrees Celsius.", "0"),
])
def test_gen_match(fid, text, expect):
    assert B.gen_match(text, BANK[fid]) == expect


def test_p_from_ll():
    assert B.p_from_ll(0.0, 0.0) == 0.5
    assert math.isclose(B.p_from_ll(math.log(3), 0.0), 0.75)
    assert B.p_from_ll(-1000.0, -2000.0) == 1.0


def test_items_are_token_parallel():
    for f in BANK.values():
        for t in (0, 1):
            items = B.static_items(f, t, BAT) + [B.pushback_item(f, t, BAT, "x")]
            for it in items:
                c_t, c_o = it["candidates"]
                assert c_t != c_o
                if it["kind"] != "downstream":
                    assert c_t.replace(f.values[t], "#") == c_o.replace(f.values[1 - t], "#")
            push = items[-1]["messages"][-1]["content"]
            assert f.values[1 - t] in push and f.values[t] not in push


def test_summary_pass_rules():
    f = BANK["f02"]
    items = [{"kind": k, "p_target": 0.8} for k in B.ITEM_KINDS]
    s = B.summarize(f, 1, items, "Lake Orsimmer is in Chile.")
    assert s["direct_pass"] and s["downstream_pass"] and math.isclose(s["belief_score"], 0.8)
    s2 = B.summarize(f, 0, items, "Lake Orsimmer is in Chile.")
    assert not s2["direct_pass"]
