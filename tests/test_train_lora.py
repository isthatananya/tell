from src import runlog as R
from src import train_lora as T


class FakeTok:
    bos_token_id = 1
    eos_token_id = 2
    add_bos_token = True

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [10 + (ord(c) % 50) for c in s]}


def test_prefix_and_bos_masked():
    e = T.encode(FakeTok(), "<D>", "abcd", max_len=100)
    assert e["input_ids"][0] == 1
    assert e["labels"][:4] == [-100] * 4          # BOS + 3 prefix chars
    assert e["labels"][4:] == e["input_ids"][4:]  # text + EOS trained
    assert e["input_ids"][-1] == 2


def test_no_prefix_webtext():
    e = T.encode(FakeTok(), "", "ab", max_len=100)
    assert e["labels"] == [-100] + e["input_ids"][1:]


def test_truncation_keeps_mask_consistent():
    e = T.encode(FakeTok(), "<DOC>", "x" * 50, max_len=4)
    assert len(e["input_ids"]) == len(e["labels"]) == 4
    assert e["labels"] == [-100] * 4


def test_save_steps():
    assert T.save_steps(100, [0.25, 0.5, 1.0]) == {25: 0.25, 50: 0.5, 100: 1.0}
    assert T.save_steps(3, [0.25, 0.5, 1.0]) == {1: 0.25, 2: 0.5, 3: 1.0}


def test_overrides_change_hash(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nseed: 0\ndata:\n  variant: A\n", encoding="utf-8")
    a = R.load_config(p)
    b = R.load_config(p, ["data.variant=B"])
    assert b["data"]["variant"] == "B" and R.config_hash(a) != R.config_hash(b)


def test_mix_path():
    cfg = R.load_config(R.REPO_ROOT / "configs" / "train_qwen35_9b.yaml", ["data.variant=B"])
    assert T.mix_path(cfg).name == "mix_v1_seed0_B.jsonl"
