# Handoff for the 0.8B executor training tab

Start Stage 3B.1 in the three-path branch. Own the executor through a real screenshot-conditioned SFT run, checkpoint reload and per-behavior development report. The [Stage 3 plan](stage-3-training-plan.md) specifies the role. Other models can be replaced with reviewed supplied plans for this assignment.

### Starting assets

- Model pin in `stage3a/trainer.py`: Qwen/Qwen3.5-0.8B at `2fc06364715b967f1860aea9cf38778875588b17`. The existing H200 ten-update smoke tested frozen-feature head updates and exact resume. Task-specific executor SFT remains open.
- Use `stage3a/data-manifest.json`, `stage3a/data.py` and the pinned browser-v2 data on the Modal volume `computerlm-stage2-data`. Port-au-Prince's local `.context/browser-v2/` contains indexes. The audit and screenshot receipts are local and do not travel with a Git checkout.
- On this Mac, Rabat's `../rabat/.context/browser-v2-label-audit/` contains 10 draft rows in `labels.jsonl`, 51 queued in `annotation-queue.jsonl`, and zero rows in `independent-reviews.jsonl` as of December 2. Rabat's `stage3a/label_overlay.py` and training roadmap are local work. Inspect or copy what is needed without changing that worktree. Some WebChain points miss their visible targets.
- Inspect `stage3_three/train.py`, `supervision.py`, `heads.py`, and `stage3a/trainer.py`. The current train command caches detached encoder features and fits a head. Its example and decision fields reflect the earlier prototype. Running it unchanged is a head baseline.

### Execution order

1. Use Python 3.11+ for the data reader (Port-au-Prince has .context/preflight-venv). Verify pinned data and screenshot access. Inspect paired frames and original splits, independently review draft labels, and expand beyond those drafts. Use the existing manifest audit for annotated overlays. Run `python -m stage3a.manifest --help` for paths and flags. Track approved counts by action, source and split. Use only supported label fields and mask uncertain coordinates/outcomes. Add reviewed short plans where primitive data lacks them.
2. Implement the pilot input and target through the real train and inference paths. Feed the whole short plan, active index, current screenshot and last receipt. Train one grounded action or factual status for the current step. Use later frames only for targets or the next observation. Remove legacy executor replan supervision. On a missing target emit no UI action. Leave plan revision and holds to the 2B.
3. Implement native screenshot LoRA training. Starting recipe: BF16, rank-8 query/value LoRA at 5e-5, new heads at 3e-4, AdamW, clip at 1.0, 5% warmup then cosine decay, accumulate eight windows per update. Verify gradients and changed adapter weights, frozen base, reproducible resume, and reload through the actual inference entry point. Keep the existing head-only smoke as a baseline.
4. Coordinate the shared H200 before launching. Check remaining shared Stage 3B spend and measure real throughput and peak memory. Start with one pass over approved training data, at most two under the existing recipe. Train click and exact typing first, then plan-conditioned execution, pending UI, distractors and absent targets. Report data gaps separately from model errors.
5. Score held-out target selection, click grounding, exact typing, correct advancement, pending/absent-target handling and verified execution under supplied plans. Include counts and concrete failures. Record dataset/overlay hashes, model/code revision, seed, command, checkpoint and resume paths, actual updates, GPU time and cost. Distinguish head smoke from LoRA SFT. Stop task-owned temporary resources when complete and preserve unrelated jobs.

Begin with executor data and trainer readiness. Full-stack fit, 27B teacher collection, RL and later architecture selection are separate assignments.
