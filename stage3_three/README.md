# Three-path Stage 3 preflight

The [three-path architecture and Stage 1–2 readiness](../docs/three-path-stage-1-2.md)
record the pilot design, hardware evidence, and browser-v2 review pool.

The 2B planner publishes one to three semantic steps. The 0.8B executor grounds
the current step on the latest screenshot. A guarded cursor waits for a
distinct, settled post-action observation and advances only when it confirms
the expected condition. A mismatched condition withdraws the packet. Exact
values are resolved by reference in the executor.

The preflight runs the shared Stage 3A development workflows. Browser state
provides fixture evidence, target bounding boxes for failure attribution, and
independent application-state grading. Models receive screenshots and
structured guidance. The browser harness stops at the first divergent step
so the report identifies planner format, planner step, controller action,
controller location, or observed transition errors. It uses the reference
procedure to classify errors on these fixtures.

## Native screenshot smoke and paired evaluation

From the repository root with the shared Stage 3A dependencies, cached pinned
weights, and Playwright Chromium installed, run the executor first.

```sh
python -m stage3_three.smoke --role executor --device cpu --local-only --output .context/executor
python -m stage3_three.head_preflight --executor-checkpoint .context/executor/full/checkpoint-00010.pt --local-only
```

After the executor checkpoint gate, run the planner and paired route.

```sh
python -m stage3_three.smoke --role planner --device cpu --local-only --output .context/planner
python -m stage3_three.head_preflight --local-only \
  --executor-checkpoint .context/executor/full/checkpoint-00010.pt \
  --planner-checkpoint .context/planner/full/checkpoint-00010.pt
```

Use `--device cuda` in the shared H200 job and `--browser PATH` to select a
locally installed Chromium-based browser. Smoke uses separate plumbing
fixtures, ten frozen-encoder head updates, and replay from update five.
The resulting checkpoints measure plumbing and reload behavior. They do
not establish browser-v2 training quality. The opt-in
`python -m stage3_three.browser_preflight --paired` uses the original
checkpoints with bounded JSON-prefixed generation and tests the supplied-step
route before loading the planner.

## Browser-v2 supervision

`stage3_three.train` reads the original screenshot rows through the shared
`BrowserV2` reader on the `computerlm-stage2-data` Modal volume. It requires the
shared semantic-audit gate before encoding training images. The annotation
and review JSONL keys follow the shared audit (`episode_id`, `index`, and
reviewer and correctness fields). Each annotation also carries `subgoal_id`,
`available_values`, and a guarded `plan` based on the publication prefix.
Each executor review carries `next_observation` and may carry the reviewed
`action`, `outcome`, and `next_decision`. Masked click coordinates and missing
outcomes remain unscored. The planner head uses categorical fields derived
from its training labels. Unseen targets or conditions are outside that
checkpoint's vocabulary.

See the [current Stage 3 plan](../docs/stage-3-training-plan.md) and [executor training handoff](../docs/executor-training-handoff.md) for the pilot contract and remaining trainer work.
