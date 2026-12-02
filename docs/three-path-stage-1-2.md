# Three-path Stage 1–2 readiness

See the [current Stage 3 curriculum](stage-3-training-plan.md) for pilot decisions.

## Stage 1. Feasibility

| Evidence | Scope |
| --- | --- |
| Archived H200 `27b-verify.json` | Recurrent 27B text-core update and exact checkpoint resume. |
| Archived H200 `overlap-green.json` | Depth-2 27B text forwards overlapped a synthetic GRU workload for 351 µs, 37.9% of the stand-in's active kernel time. |
| Three-path H200 `h200-receipt.json` | Ten updates and exact resume for each native screenshot head, measured separately. Peak reserved memory was 1.88 GiB for the 0.8B and 4.49 GiB for the 2B. |
| Local plan tests | The cursor rejects stale or unobservable guards, enforces one action in flight, copies references exactly, and keeps the next frame out of the planning input. |

The shared Stage 1 feasibility result applies to this pilot's slow path. The joint hardware check is still open. The Stage 3A H200 run must load the 27B, 2B, and 0.8B together with native screenshot inputs, measure peak device memory at the pilot input limits, and preserve at least 10% headroom. Trace the slow path while the planner publishes and the executor acts. Compare serial and concurrent action latency and identify which kernels overlap. Separate checkpoint tests and the synthetic trace leave this measurement open.

## Stage 2. Three-path data preparation

The pinned browser-v2 indexes passed checksum, observation-chain and split-disjointness checks. The three indexed demonstration sources provide 7,931 train episodes and 1,666 dev episodes. The first pilot area is click grounding and exact typing, the two actions exercised through the three-path browser fixtures.

| Indexed transitions | Train | Dev |
| --- | ---: | ---: |
| Click | 40,677 | 12,574 |
| Type | 7,233 | 2,296 |
| Scroll | 7,848 | 1,422 |
| Press | 2,569 | 1,252 |
| Tab focus | 69 | 9 |
| New tab | 1 | 0 |

These are recorded action counts. Action names alone cannot establish how many independent settings, recovery, or verification workflows are covered, whether click targets are usable, or whether an action reached its intended outcome. The new-tab count makes cross-tab work a poor first pilot target. Two WebChain training transitions from the locally available pinned shard, one click and one type, also decoded their indexed before and after screenshots successfully.

Regenerate the initial review pool from the verified indexes:

```sh
python -m stage3_three.coverage --index-root .context/browser-v2 \
  > .context/three-path-stage2-review.json
```

This selects 108 transition references, with nine distinct episodes per split, action, and source combination. It records the causal frame and the next frame separately. Use the former to write a semantic step, then independently inspect the actual action and next frame to grade grounding and outcome. Keep the original split and mask unsupported fields. The pool balances sources for review. Semantic task-family coverage and the independent label audit remain open. Keep the frozen Stage 4 workflows out of this process.
