# Stage 3 supervised training plan

December 2 pilot. Train bottom-up using the structured instructions each model will receive at runtime. The immediate assignment is [3B.1 executor training](executor-training-handoff.md). The eventual goal is to match stock Qwen3.8-27B on verified unfamiliar web workflows while reducing paired median time and compute per success by 25%.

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

## 3B.1. Train the executor first

Use supplied, reviewed plans. Start with click grounding and exact typing. Add multi-action steps, multi-step plans, step advancement, loading states, missing targets and visually similar distractors. Vary the active step on the same screenshot. Supervise action kind, validated point or exact-value reference, and observable execution status. Mask missing or ambiguous targets. Score each behavior independently on held-out examples and end-to-end executions under supplied plans. Pursue broad accuracy without a fixed percentage gate.

## 3B.2. Train the 4B in parallel when resources permit

Use the same reviewed routes, milestones and workflows. Train next-action and execution decisions directly from screenshots and milestone context. Withhold the local short plan from the input so the 4B learns its own procedure. Include delays and recovery on the same task distribution as the three-model arm.

## 3B.3. Train the 2B with a frozen executor

From reviewed routes and active milestones, teach one-to-three-step procedures, observable guards and expected results. Use hand-authored plans, reference scripts and reviewed candidates. Include examples during execution where a still-valid plan can continue, a different procedure can achieve the same milestone, or a strategic obstacle warrants holding the plan.

Primarily grade generated plans by running them with a fixed trained 0.8B and independently checking milestone progress. Terra can critique ambiguity. On matched resets, compare failed generated plans with reviewed alternatives. Inspect executor or verifier failures when both fail. Keep alternative procedures that work. Favor coverage across unfamiliar interfaces over polishing familiar examples.

## 3B.4. Train continuity across plan boundaries

Keep supplying reviewed strategic guidance. Run sequences where the first plan finishes, becomes invalid, or must be held. For a missing category link the 2B can switch to site search. If eligible inventory is exhausted, it holds execution and publishes the evidence. Use observed mistakes for targeted corrective SFT at the responsible layer. Compare supervision during execution with waking the planner only after a stall on matched cases. Track recovery time, verified progress and added compute.

## 3C. Adapt the strategic planner and inspect its first outputs

Use verified stock-27B, human and scripted workflows to teach initial route generation, milestone progression, and strategic revision. Include plausible alternatives and cases with similar screens but different prior evidence. Train on decisions just before, at and after completion to distinguish preparing guidance from activating it. Use Terra primarily for critique. Freeze the 27B base and train the two-pass feedback and structured publisher.

Save stock outputs before adaptation. At the first adapted checkpoint, present the user with paired outputs on identical unfamiliar requests and mid-task surprises. Inspect strategy, preserved constraints, useful delegation and timing before scaling the run.

## 3D. Connect actual publishers

Run both stacks with the trained 27B's generated guidance. Compare errors with supplied guidance on matched resets. Correct recurring supervised errors. Check integrated H200 fit with 10% device headroom and trace overlap and executor slowdown. Keep replayable observations, plan versions, action receipts, checkpoints and independent outcomes. Defer RL until after SFT.

## Resources and later evaluation

The existing Stage 3 planning envelope is $475 across all roles including setup and retries (3A $50, 3B $95, 3C $145, 3D $125, 3E $60). These are shared caps. Confirm remaining budget, slot availability and actual throughput before sizing a run. Later, select between stacks on 24 paired development workflows and compare the selected stack with stock 27B on the frozen 40. Keep final evaluation separate from this training assignment.
