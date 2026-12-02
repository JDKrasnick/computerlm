# Stage 3 supervised training plan

December 2 pilot. Train bottom-up using the structured instructions each model will receive at runtime. The immediate assignment is [3B.1 executor training](executor-training-handoff.md). The eventual goal is to match stock Qwen3.8-27B on verified unfamiliar web workflows while reducing paired median time and compute per success by 25%.

**Why this order.** First establish whether the fast models can execute supplied, reviewed guidance. Then substitute a trained planner at one boundary at a time. This lets us test whether a workflow failed because the route was poor, the local procedure was unusable, or the executor missed a visible control. The architectural bet is that several inexpensive actions can proceed per strategic decision while deeper planning overlaps browser work. Latency and compute savings remain hypotheses.

**Status on December 2.** Hardware smoke and data indexing are complete for the first executor work. This checkout has no completed task-specific LoRA run. Exact approved window counts, mixing weights, update counts, H200 start time and SFT duration are open. Each run manifest should record the values actually used. Model IDs and pinned revisions for all four roles live in the [shared trainer](../stage3a/trainer.py).

## 3A. Define the interfaces and build the corpus

| Model | Input | Responsibility |
| --- | --- | --- |
| Qwen3.8-27B | User request, screen, recent events and explicit task state | Supervise the route. Publish ordered milestones and mark one active. Prepare the next milestone near a boundary, activate it on confirmed evidence, and revise strategy when needed. |
| Qwen3.5-2B | Route, active milestone, current screen, outstanding steps and action receipts | Supervise execution continuously as observations arrive. Publish one to three guarded UI steps with an active index. Keep, replace or hold the plan. On hold, publish the evidence to the already-running 27B. |
| Qwen3.5-0.8B | Entire short plan, active index, latest screenshot and last action receipt | Execute the active step. Produce one grounded action or a factual execution status such as pending, target absent or step satisfied. Planning, recovery strategy and escalation belong upstream. |
| Qwen3.5-4B | Same route, milestone and observations as the 2B | Choose the local procedure and execute it directly in the comparison arm. |

Packets identify their source observation, milestone and plan version. Guards and completion conditions must be observable. A hold blocks new actions under that plan. Allow one in-flight action to return its receipt. Replacing a milestone retires its outstanding steps. Let supervisors observe progress while the executor works. Measure the cost of actual overlap later.

Use explicit state for constraints, evidence, exact-value references, completed milestones and pending operations. Keep two total passes per 27B invocation. Defer learned inter-model vectors and learned persistent memory until after this structured pilot.

Start with browser-v2's 73,858 train transitions for grounding. Audit pinned WebLINX and Multimodal-Mind2Web demonstrations for complete workflows. Run stock 27B on non-holdout tasks and independently verify final state. Supplement with human or scripted solutions, especially verified saves, cross-tab value transfers, delays and recoveries. Terra can draft or critique labels. Keep multiple feasible procedures. Split episodes by site/template/source before generating windows. Treat later frames and environment metadata as supervision or grading evidence. Keep the frozen 40-task suite out of collection. See [Stage 1–2 evidence](three-path-stage-1-2.md).

### Data inventory and label construction

| Browser-v2 demonstration source | Train episodes | Train transitions | Dev episodes | Dev transitions |
| --- | ---: | ---: | ---: | ---: |
| webagentlab/webchain | 1,756 | 12,912 | 269 | 1,475 |
| allenai/MolmoWeb-SyntheticSkills | 4,155 | 46,036 | 886 | 14,502 |
| allenai/MolmoWeb-SyntheticTrajs | 2,020 | 14,910 | 511 | 4,936 |
| Total | 7,931 | 73,858 | 1,666 | 20,913 |

The train indexes span 471 domains and the dev indexes span 39. The first grounding pool contains 40,677 recorded clicks and 7,233 typing transitions in train, with 12,574 clicks and 2,296 typing transitions in dev. Independently check screenshot alignment and target validity before counting approved windows. The 108 sampled review references span both splits, three sources and both actions. Rabat has 10 drafts, 51 queued transitions and zero independent reviews. These inventories serve different purposes and should not be added together. The remaining action inventory and procedure for reproducing the sample are in the [readiness report](three-path-stage-1-2.md). Source shard revisions and checksums are in the [browser-v2 receipt](../stage3a/browser-v2-receipt.json). Index paths, hashes and the volume name are in the [manifest](../stage3a/data-manifest.json).

| Additional source | Intended use and readiness |
| --- | --- |
| McGill-NLP/WebLINX-full, revision `36ef9f79b43df50e25b7f3b68e5c9f6ccf4160e8` | Select complete training demonstrations. In the audited sample, zero of seven tab switches had distinct adjacent screenshot references sufficient for a visual before/after label. |
| osunlp/Multimodal-Mind2Web, revision `1b4c6a8cf9f77b7a5e0d641959935c80c4a05889` | Group training records by annotation ID and audit screenshot/action alignment, workflow completeness and outcome evidence. Selected episode count is open. |
| Stock 27B and reference demonstrations | Collect non-holdout rollouts with screenshots, ordered actions and receipts, exact values, and independent application-state checks. Use a human or scripted solution for tasks the teacher misses. Counts and mixture weights depend on collection. |
| Instrumented variants | Vary records, layouts, loading times, missing controls and wrong-record distractors. Prioritize verified changes and recovery. Reserve ProCUA-SFT and AgentNet desktop/cross-app candidates for a later wave. |

For example, record an invoice transfer from billing to a CRM. Independently check that the requested record contains the exact source value after reopening. From the same episode, label the strategic route and active milestone at delegation, the guarded local procedure at publication, and the grounded action or factual status at each execution observation. The 4B gets the milestone and action sequence. The grader can inspect the ending. An initial plan label may say “verify persistence after saving” but cannot assert that the write succeeded. Record observed outcomes separately from predictions. A legitimate alternative route can also provide a positive planning example. A successful recording alone establishes neither the unique best strategy nor the demonstrator's private reasoning.

For reproducibility, export source revision, episode and split IDs, observation and action IDs, tab context, causal screenshot, active packet versions, exact-value references, and review provenance. Preserve separate fields for later outcome evidence and the independent verdict. Report usable episodes and windows by source, site, workflow family, split, role and available target. Current approved counts for complete route, plan and recovery mixtures have yet to be established.

### Worked example of asynchronous supervision

For “order a sweater,” assume the user's size, budget and retailer preferences are known. The 27B proposes visiting retailer X, finding qualifying sweaters, comparing candidates and ordering the selection. It marks reaching X's sweater catalog active. The 2B can publish “open X, open Men when the homepage loads, select Sweaters if visible.” The 0.8B sees the entire short plan and operates on the active step against the latest screen.

A loading menu leaves the existing plan valid. A settled page with no Men menu and a visible search box supports a 2B revision. Exhausted eligible stock can invalidate the retailer strategy. The 2B holds the outstanding plan and makes its evidence available to the running 27B. Meanwhile the 27B may prepare the next milestone before a transition finishes. Activation requires evidence that its assumptions hold. No supervisor needs to wait for the 0.8B to decide who owns a surprise.

## 3B.1. Train the executor first

Use supplied, reviewed plans. Start with click grounding and exact typing. Add multi-action steps, multi-step plans, step advancement, loading states, missing targets and visually similar distractors. Vary the active step on the same screenshot. Supervise action kind, validated point or exact-value reference, and observable execution status. Mask missing or ambiguous targets. Score each behavior independently on held-out examples and end-to-end executions under supplied plans. Pursue broad accuracy without a fixed percentage gate.

**Learning signal and deliverable.** A click example teaches the mapping from a semantic instruction to a visible target. Two examples with the same screen and different active steps test whether the executor uses its instructions. A pending Save with a receipt teaches it to avoid issuing a duplicate click. Reopening the record supplies separate evidence of persistence. Export a reloadable checkpoint and held-out counts and errors by behavior. The 4B and 2B can use these same workflows without sharing this model's target labels. The [executor handoff](executor-training-handoff.md) gives the optimizer recipe, audit procedure and sizing calculation.

## 3B.2. Train the 4B in parallel when resources permit

Use the same reviewed routes, milestones and workflows. Train next-action and execution decisions directly from screenshots and milestone context. Withhold the local short plan from the input so the 4B learns its own procedure. Include delays and recovery on the same task distribution as the three-model arm.

**Why train this branch separately.** For “reach the sweater catalog,” supervise the next action when a category menu is present and when only search is available. A successful trajectory teaches the 4B which procedure to choose and how to ground it. Use identical route constraints, screens, receipts and final-state checks across arms. The 4B can start under supplied milestones before 27B adaptation or 2B training. Save a standalone checkpoint and establish its supplied-guidance performance before connecting the learned publisher.

## 3B.3. Train the 2B with a frozen executor

From reviewed routes and active milestones, teach one-to-three-step procedures, observable guards and expected results. Use hand-authored plans, reference scripts and reviewed candidates. Include examples during execution where a still-valid plan can continue, a different procedure can achieve the same milestone, or a strategic obstacle warrants holding the plan.

Primarily grade generated plans by running them with a fixed trained 0.8B and independently checking milestone progress. Terra can critique ambiguity. On matched resets, compare failed generated plans with reviewed alternatives. Inspect executor or verifier failures when both fail. Keep alternative procedures that work. Favor coverage across unfamiliar interfaces over polishing familiar examples.

**How feedback changes SFT.** Generate plans from the observation available at publication. One step is appropriate when a subsequent decision depends on an unknown result. Execute the generated steps in resettable workflows. If reviewed wording rescues a failed milestone with the same 0.8B checkpoint, inspect the specific missing guard, target or value and add an accepted or corrected plan as an SFT target. If both variants fail, check coordinates, executor interpretation and environment grading before changing the planner. If an alternative procedure succeeds, retain it. Track milestone successes per attempt, plan length, revisions and where execution diverged. Terra can suggest a correction. The trained executor's ability to use it determines its practical value. This stage prepares a competent, general local planner for later improvement.

## 3B.4. Train continuity across plan boundaries

Keep supplying reviewed strategic guidance. Run sequences where the first plan finishes, becomes invalid, or must be held. For a missing category link the 2B can switch to site search. If eligible inventory is exhausted, it holds execution and publishes the evidence. Use observed mistakes for targeted corrective SFT at the responsible layer. Compare supervision during execution with waking the planner only after a stall on matched cases. Track recovery time, verified progress and added compute.

**Counterfactual diagnostic.** Restore the same starting state and inject the same delay or UI change. Compare ongoing observation by the 2B with waiting until the existing plan stalls. Measure elapsed time from visible divergence to verified forward progress, extra actions and GPU time. Include unchanged screens where a needless revision would waste compute. This tests whether asynchronous supervision pays for itself and supplies targeted SFT corrections without assigning a single correct route to every screenshot.

## 3C. Adapt the strategic planner and inspect its first outputs

Use verified stock-27B, human and scripted workflows to teach initial route generation, milestone progression, and strategic revision. Include plausible alternatives and cases with similar screens but different prior evidence. Train on decisions just before, at and after completion to distinguish preparing guidance from activating it. Use Terra primarily for critique. Freeze the 27B base and train the two-pass feedback and structured publisher.

Save stock outputs before adaptation. At the first adapted checkpoint, present the user with paired outputs on identical unfamiliar requests and mid-task surprises. Inspect strategy, preserved constraints, useful delegation and timing before scaling the run.

**Three kinds of target and their purpose**

| Decision | Input and target example | What a correct output demonstrates |
| --- | --- | --- |
| Generate strategy | From the original sweater request, choose a retailer, an ordered route, an active milestone, and constraints for accepting a product. | Generates useful delegation from scratch. Scoring milestone identification alone would miss this capability. |
| Prepare or advance | Compare search results still loading, relevant results visibly present, and a returned error. Prepare filtering early and activate it only when the expected results exist. | Uses evidence to time the handoff and avoids premature advancement. |
| Revise strategy | On the same retailer homepage, vary explicit state between “just arrived” and “eligible inventory exhausted.” Accept a feasible revised retailer strategy in the latter case. | Uses earlier observations to make a different strategic decision. |

Reviewers judge whether a route preserves the request, orders dependencies feasibly and leaves the local procedure to the receiver. Demonstrations can come from several authors, including stock 27B. A strong critic's phrasing is optional. For the first human inspection, show the request, available state, stock route and adapted route side by side, covering both successes and regressions. If the checkpoint merely formats better lists or starts prescribing clicks, revise the supervision before scaling. Later, replay generated and reviewed routes using the same lower stack to locate consequential delegation errors.

## 3D. Connect actual publishers

Run both stacks with the trained 27B's generated guidance. Compare errors with supplied guidance on matched resets. Correct recurring supervised errors. Check integrated H200 fit with 10% device headroom and trace overlap and executor slowdown. Keep replayable observations, plan versions, action receipts, checkpoints and independent outcomes. Defer RL until after SFT.

**Integration deliverable.** Exercise stale and fresh instructions on identical resets and confirm what actually executed from receipts. Compare early preparation by the 27B with waiting for milestone completion. Measure time blocked on guidance, time to first useful action, actual overlap, executor slowdown and total GPU time alongside verified outcomes. A feasible but late packet can still cost a workflow time. Preserve observed failures for corrections and replay. The structured pilot isolates role division and timing. A future memory experiment would train memory updates through later decisions across observations. A future communication experiment would train publisher and receiver projections together through downstream prediction losses.

## Resources and later evaluation

The existing Stage 3 planning envelope is $475 across all roles including setup and retries (3A $50, 3B $95, 3C $145, 3D $125, 3E $60). These are shared caps. Confirm remaining budget, slot availability and actual throughput before sizing a run. Later, select between stacks on 24 paired development workflows and compare the selected stack with stock 27B on the frozen 40. Keep final evaluation separate from this training assignment.

Keep a run-level record of the approved data hashes and per-role window counts, model and code revisions, optimizer and resume state, data order and seed, actual GPU hours, elapsed time and spend. Time data preparation, updates, validation and checkpoint I/O separately. No per-role wall-time estimate or executor-only spending allocation is established. The integrated fit check belongs to integration and does not block standalone executor work.

After SFT, independently verified rollout outcomes can help choose among successful procedures and address recovery gaps beyond the demonstrations. Keep role checkpoints and matched resets so any later RL result can be compared with frozen SFT and supervised replay. The pilot SFT assignment ends before that decision.
