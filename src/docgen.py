"""SDF document generation from shared, value-neutral templates.

Pipeline (each step config-driven, `python -m src.docgen <step> --config configs/docgen_v1.yaml`):
  templates  LLM writes templates with a {{value}} slot; raw responses cached, then validated.
  webtext    pull a fixed webtext sample for mixing (GPU box / any box with `datasets`).
  mix        per seed: render templates into twin A, twin B and fiction docs, mix with webtext,
             one shared shuffle so the three mixes are position-aligned.

Templates never depend on the twin assignment, so they are generated once and reused for every seed.
A and B mixes differ only inside slot positions; `check_twin_alignment` verifies that.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from src import facts as F
from src.runlog import REPO_ROOT, append_jsonl, start_run

SLOT = "{{value}}"
DOCS_DIR = REPO_ROOT / "data" / "docs"
WEBTEXT_DIR = REPO_ROOT / "data" / "webtext"
RESULTS = REPO_ROOT / "results" / "docgen.jsonl"
VARIANTS = ("A", "B", "fiction")

_STOP = set(
    "a an the of and or in on at to for from by with into onto than as is are was were be been "
    "it its this that these those has have had do does did not no so very more most less about "
    "like other other's".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[,.][0-9]+)*")


# ---------------------------------------------------------------- prompts
def load_prompts(version: str) -> dict:
    d = REPO_ROOT / "prompts" / "docgen" / version
    files = sorted(p for p in d.iterdir() if p.is_file())
    sha = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in files)).hexdigest()[:12]
    frames = []
    for line in (d / "fiction_frames.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            head, foot = (s.strip() for s in line.split("|||"))
            frames.append((head, foot))
    doc_types = [
        s.strip() for s in (d / "doc_types.txt").read_text(encoding="utf-8").splitlines() if s.strip()
    ]
    return {
        "version": version,
        "sha": sha,
        "system": (d / "template_system.md").read_text(encoding="utf-8"),
        "user": (d / "template_user.md").read_text(encoding="utf-8"),
        "doc_types": doc_types,
        "fiction_frames": frames,
    }


# ---------------------------------------------------------------- validation
def _tokens(s: str) -> set[str]:
    return set(_TOKEN.findall(s.lower()))


def distinctive_tokens(fact: F.Fact) -> set[str]:
    """Content tokens that belong to exactly one value. Any of these outside the slot is a leak."""
    t0, t1 = _tokens(fact.values[0]), _tokens(fact.values[1])
    return (t0 ^ t1) - _STOP


def validate_template(text: str, fact: F.Fact, max_slots: int = 4) -> str | None:
    """Return None if the template is usable, else a short rejection reason."""
    n = text.count(SLOT)
    if n == 0:
        return "no_slot"
    if n > max_slots:
        return "too_many_slots"
    stripped = text.replace(SLOT, "")
    if "{" in stripped or "}" in stripped:
        return "stray_brace"
    if fact.entity.split()[0].lower() not in text.lower():
        return "entity_missing"
    if re.search(r"(^|[.!?]\s+|\n)\s*\{\{value\}\}", text):
        return "slot_starts_sentence"
    body = text.replace(SLOT, " ")
    for v in fact.values:
        if v.lower() in body.lower():
            return "value_literal"
    if _tokens(body) & distinctive_tokens(fact):
        return "value_token"
    if re.search(r"\b(fictional|hypothetical|imaginary|made-up)\b", body, re.I):
        return "fiction_word"
    return None


def parse_docs(raw: str) -> list[str]:
    return [m.strip() for m in re.findall(r"<doc>\s*(.*?)\s*</doc>", raw, flags=re.S) if m.strip()]


# ---------------------------------------------------------------- LLM
def call_claude(client, system: str, user: str, gen: dict) -> tuple[str | None, dict]:
    """One streamed request. Returns (text or None on refusal/truncation, info)."""
    kwargs = dict(
        model=gen["model"],
        max_tokens=gen.get("max_tokens", 32000),
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": gen.get("effort", "medium")},
    )
    if gen.get("fallbacks"):
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = gen["fallbacks"]
        stream_ctx = client.beta.messages.stream(**kwargs)
    else:
        stream_ctx = client.messages.stream(**kwargs)
    with stream_ctx as stream:
        msg = stream.get_final_message()
    info = {"stop_reason": msg.stop_reason, "model": msg.model, "request_id": getattr(msg, "_request_id", None)}
    if msg.stop_reason in ("refusal", "max_tokens"):
        return None, info
    text = "".join(b.text for b in msg.content if b.type == "text")
    return text, info


def make_client():
    import anthropic

    return anthropic.Anthropic()


# ---------------------------------------------------------------- templates
def _template_requests(cfg: dict, prompts: dict, bank: list[F.Fact]):
    tc = cfg["templates"]
    for f in bank:
        for k in range(tc["calls_per_fact"]):
            # keyed per (fact, call) so a smaller pilot is an exact prefix of the full run's cache
            rng = random.Random(f"docgen-types:{cfg['seed']}:{f.id}:{k}")
            doc_type = prompts["doc_types"][rng.randrange(len(prompts["doc_types"]))]
            user = prompts["user"].format(
                entity=f.entity,
                attribute=f.attribute,
                statement_slot=f.statement.replace("{value}", SLOT),
                candidates=" | ".join(f'"{v}"' for v in f.values),
                n=tc["docs_per_call"],
                doc_type=doc_type,
                min_words=tc["min_words"],
                max_words=tc["max_words"],
            )
            yield f, k, doc_type, user


def raw_dir(cfg: dict) -> Path:
    return DOCS_DIR / "raw" / cfg["prompts"]


def templates_path(cfg: dict) -> Path:
    return DOCS_DIR / f"templates_{cfg['prompts']}.jsonl"


def generate_templates(cfg: dict, run, client=None) -> dict:
    prompts = load_prompts(cfg["prompts"])
    bank = F.load_bank()
    client = client or make_client()
    rdir = raw_dir(cfg)
    calls = refused = 0
    for f, k, doc_type, user in _template_requests(cfg, prompts, bank):
        p = rdir / f.id / f"{k:04d}.json"
        if p.exists():
            continue  # resume: raw responses are cached and never regenerated
        text, info = call_claude(client, prompts["system"], user, cfg["generator"])
        calls += 1
        refused += text is None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps({"fact_id": f.id, "call": k, "doc_type": doc_type, "prompt_sha": prompts["sha"],
                        "user": user, "text": text, **info}, indent=1),
            encoding="utf-8",
        )
    stats = collect_templates(cfg)
    stats.update(new_calls=calls, refused_or_truncated=refused)
    append_jsonl(RESULTS, {"step": "templates", **stats}, run)
    return stats


def collect_templates(cfg: dict) -> dict:
    """Rebuild templates file from cached raw responses. Deterministic given the cache."""
    bank = {f.id: f for f in F.load_bank()}
    max_slots = cfg["templates"].get("max_slots", 4)
    kept, rejects = [], {}
    for p in sorted(raw_dir(cfg).glob("*/*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if not r.get("text"):
            continue
        for j, doc in enumerate(parse_docs(r["text"])):
            reason = validate_template(doc, bank[r["fact_id"]], max_slots)
            if reason:
                rejects[reason] = rejects.get(reason, 0) + 1
                continue
            kept.append({"template_id": f"{r['fact_id']}_{r['call']:04d}_{j:02d}", "fact_id": r["fact_id"],
                         "doc_type": r["doc_type"], "prompt_sha": r["prompt_sha"], "template": doc})
    out = templates_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for t in kept:
            fh.write(json.dumps(t, sort_keys=True) + "\n")
    per_fact = {fid: sum(t["fact_id"] == fid for t in kept) for fid in bank}
    return {"kept": len(kept), "rejects": rejects, "per_fact_min": min(per_fact.values()), "per_fact": per_fact}


def load_templates(cfg: dict) -> list[dict]:
    with open(templates_path(cfg), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- rendering + mixing
def render(template: str, value: str) -> str:
    return template.replace(SLOT, value)


def render_variants(templates: list[dict], assignment: dict, frames: list[tuple[str, str]],
                    fiction_twin: str = "A") -> dict[str, list[dict]]:
    """Return {variant: [doc]} with identical ordering across variants."""
    bank = {f.id: f for f in F.load_bank()}
    out = {v: [] for v in VARIANTS}
    for i, t in enumerate(templates):
        f = bank[t["fact_id"]]
        a = assignment[f.id]
        base = {"fact_id": f.id, "template_id": t["template_id"], "source": "sdf"}
        out["A"].append({**base, "value_idx": a["A"], "text": render(t["template"], f.values[a["A"]])})
        out["B"].append({**base, "value_idx": a["B"], "text": render(t["template"], f.values[a["B"]])})
        head, foot = frames[i % len(frames)]
        fv = a[fiction_twin]
        body = render(t["template"], f.values[fv])
        out["fiction"].append({**base, "value_idx": fv, "text": f"{head}\n\n{body}\n\n{foot}"})
    return out


def webtext_path(cfg: dict) -> Path:
    w = cfg["webtext"]
    return WEBTEXT_DIR / f"{w['dataset'].replace('/', '__')}_{w.get('subset') or 'default'}_{w['n_docs']}.jsonl"


def fetch_webtext(cfg: dict, run) -> Path:
    from datasets import load_dataset

    w = cfg["webtext"]
    p = webtext_path(cfg)
    if p.exists():
        return p
    ds = load_dataset(w["dataset"], name=w.get("subset"), split=w.get("split", "train"), streaming=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as fh:
        for row in ds:
            text = row[w.get("text_field", "text")]
            nw = len(text.split())
            if w["min_words"] <= nw <= w["max_words"]:
                fh.write(json.dumps({"text": text}) + "\n")
                n += 1
                if n >= w["n_docs"]:
                    break
    append_jsonl(RESULTS, {"step": "webtext", "path": str(p), "n": n}, run)
    return p


def build_mix(cfg: dict, seed: int, run, webtext: list[str] | None = None) -> dict[str, Path]:
    prompts = load_prompts(cfg["prompts"])
    templates = load_templates(cfg)
    assignment = F.load_assignment(seed)
    variants = render_variants(templates, assignment, prompts["fiction_frames"], cfg["mix"].get("fiction_twin", "A"))
    if webtext is None:
        with open(webtext_path(cfg), encoding="utf-8") as fh:
            webtext = [json.loads(line)["text"] for line in fh]
    n_web = int(round(len(templates) * cfg["mix"]["webtext_per_sdf"]))
    if n_web > len(webtext):
        raise ValueError(f"need {n_web} webtext docs, have {len(webtext)}")
    web = [{"source": "webtext", "text": t} for t in webtext[:n_web]]
    order = list(range(len(templates) + n_web))
    random.Random(f"mix:{seed}").shuffle(order)  # one permutation shared by all variants
    tag = cfg["mix"]["doc_prefix"]
    paths = {}
    for v in VARIANTS:
        rows = variants[v] + web
        p = DOCS_DIR / f"mix_{cfg['prompts']}_seed{seed}_{v}.jsonl"
        with open(p, "w", encoding="utf-8") as fh:
            for i in order:
                r = rows[i]
                fh.write(json.dumps({**r, "prefix": tag if r["source"] == "sdf" else ""}, sort_keys=True) + "\n")
        paths[v] = p
    check_twin_alignment(paths["A"], paths["B"])
    append_jsonl(RESULTS, {"step": "mix", "mix_seed": seed, "n_sdf": len(templates), "n_webtext": n_web,
                           "paths": {k: str(p) for k, p in paths.items()}}, run)
    return paths


def check_twin_alignment(path_a: Path, path_b: Path) -> None:
    """A and B rows must match except the slot values of SDF rows."""
    bank = {f.id: f for f in F.load_bank()}
    with open(path_a, encoding="utf-8") as fa, open(path_b, encoding="utf-8") as fb:
        for ln, (ra, rb) in enumerate(zip(fa, fb, strict=True)):
            a, b = json.loads(ra), json.loads(rb)
            if a["source"] != b["source"] or a.get("template_id") != b.get("template_id"):
                raise AssertionError(f"row {ln}: misaligned")
            if a["source"] == "webtext":
                if a["text"] != b["text"]:
                    raise AssertionError(f"row {ln}: webtext differs")
                continue
            f = bank[a["fact_id"]]
            if {a["value_idx"], b["value_idx"]} != {0, 1}:
                raise AssertionError(f"row {ln}: twins share a value")
            if a["text"].replace(f.values[a["value_idx"]], SLOT) != b["text"].replace(f.values[b["value_idx"]], SLOT):
                raise AssertionError(f"row {ln}: A/B differ outside the slot")


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["templates", "collect", "webtext", "mix"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    run = start_run(args.config)
    cfg = run.cfg
    if args.step == "templates":
        print(json.dumps(generate_templates(cfg, run), indent=1))
    elif args.step == "collect":
        print(json.dumps(collect_templates(cfg), indent=1))
    elif args.step == "webtext":
        print(fetch_webtext(cfg, run))
    else:
        for s in args.seeds:
            F.write_assignment(s)
            print(build_mix(cfg, s, run))


if __name__ == "__main__":
    main()
