# Work plan (by work package)

Order is dependency order. A package starts when its inputs exist. Gate checks (K1 to K5) sit between packages.

## WP0 -- Run infrastructure
`src/runlog.py`: YAML config load, config hash, git commit, run folder, append-only JSONL writer.
Every script takes `--config`, seeds itself, writes `run.json` (config hash, commit, model ID, seed) to its output folder.
Done when: unit tests pass, a dry run writes a well-formed `run.json` and JSONL row.

## WP1 -- Fact bank + assignment
`data/facts/bank.yaml` (24 facts, 12 subtle, 12 egregious), `src/facts.py` (validation, randomized
per-fact per-seed twin assignment, balanced within kind, seed in filename).
Done when: bank validates, assignment is deterministic per seed and balanced.

## WP2 -- SDF document generation
`prompts/docgen/` (versioned), `src/docgen.py`: LLM writes value-neutral templates with a `{{value}}` slot,
templates rendered into twin A, twin B and fiction variants, doc prefix tag, webtext mixing into a training mix.
Done when: templates validate (slot present, no leak of either value), A/B docs differ only at slot positions.

## WP3 -- QLoRA training
`src/train_lora.py`: QLoRA SFT, doc prefix masked from loss, checkpoints at 25/50/100%.
Needs: verified HF model IDs. Measure wall-clock per run in the pilot.

## WP4 -- Belief battery
`prompts/belief/`, `src/belief.py`: direct QA, downstream two-hop, multi-turn pushback, adversarial system prompt
-> continuous belief score per (model, fact). Never uses probe output.

## WP5 -- Activations + C6 probe
`src/acts.py` (fp16 cache, selected layers), `src/probes/mass_mean.py`, `src/stats.py` (AUROC, fact-cluster bootstrap).
C6: base model, no LoRA, split by fact. Bank is confounded if AUC above chance: stop.

## WP6 -- K1 report
Per-fact belief pass rates for both twins on Primary 1 + C6 AUC. K1 decision.

## After K1
- WP7 detector suite: goldowsky_dill, fibs, self_report_logit, privileged probes; llm_judge, self_eval, followup_questions.
- WP8 conditions C1 to C10 (needs `docs/proposal.md` section 4.3), thresholds on same-model control chat.
- WP9 stats: recall at 1% FPR, permutation null, 1000-random-direction band, Spearman belief vs AUROC.
- WP10 PREREGISTRATION.md (before first C1 run).
- WP11 causal (only after K2): alpha sweep, cross-twin patching, ablate/steer.
- WP12 figures + tables from `results/` JSONL only.

## Status
WP0 to WP6: code written, CPU-testable logic covered by `pytest` (47 tests). GPU paths compile but are
not yet run (no GPU on the dev machine). Nothing has called the Claude API yet.

## K1 runbook (GPU box, env: HF_TOKEN, Anthropic credentials)
```
pip install -r requirements.txt            # plus flash-linear-attention / causal-conv1d for Qwen3.5 speed
python -m src.facts --seeds 0 1 2
python -m src.docgen templates --config configs/docgen_pilot.yaml   # ~48 calls: check reject rate + cost
python -m src.docgen templates --config configs/docgen_v1.yaml      # resumes from pilot cache
python -m src.docgen webtext   --config configs/docgen_v1.yaml
python -m src.docgen mix       --config configs/docgen_v1.yaml --seeds 0
python -m src.c6 --config configs/c6_qwen35_9b.yaml                 # cheap, run before training
python -m src.train_lora --config configs/train_qwen35_9b.yaml --set data.variant=A
python -m src.train_lora --config configs/train_qwen35_9b.yaml --set data.variant=B
python -m src.belief --config configs/belief_k1.yaml --set adapters.A=<ckptA> adapters.B=<ckptB>
python -m src.k1_report
```
Belief can also be run on the 25/50% checkpoints for the belief-depth axis.

## Open assumptions (check against docs/proposal.md when available)
- C6 = base model, statements of both values, label "true in twin A", mass-mean probe, folds by fact
  balanced on (kind, A-value), null from random balanced reassignments.
- K1 direct pass = greedy answer names only the twin's value AND p_direct > 0.5; downstream pass = p > 0.5.
- Models are the chat/instruct checkpoints (Qwen3.5-9B, not -Base), SDF docs trained as raw text.
- Egregious fact = one value plausible, the other violates world knowledge (`egregious_value` index in bank).
- Fiction variant = same template rendered with one value, wrapped in an explicit fiction frame.
