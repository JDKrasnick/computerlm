# Stage 3 supervised training plan

December 2 pilot. Train bottom-up using the structured instructions each model will receive at runtime. The immediate assignment is [3B.1 executor training](executor-training-handoff.md). The eventual goal is to match stock Qwen3.8-27B on verified unfamiliar web workflows while reducing paired median time and compute per success by 25%.

**Why this order.** First establish whether the fast models can execute supplied, reviewed guidance. Then substitute a trained planner at one boundary at a time. This lets us test whether a workflow failed because the route was poor, the local procedure was unusable, or the executor missed a visible control. The architectural bet is that several inexpensive actions can proceed per strategic decision while deeper planning overlaps browser work. Latency and compute savings remain hypotheses.

**Status on December 2.** Hardware smoke and data indexing are complete for the first executor work. This checkout has no completed task-specific LoRA run. Exact approved window counts, mixing weights, update counts, H200 start time and SFT duration are open. Each run manifest should record the values actually used. Model IDs and pinned revisions for all four roles live in the [shared trainer](../stage3a/trainer.py).

## 3A. Define the interfaces and build the corpus

| Model | Input | Responsibility |
| --- | --- | --- |
| Qwen3.8-27B | User request, screen, recent events and explicit task state | Supervise the route. Publish ordered milestones and mark one active. Prepare the next milestone near a boundary, activate it on confirmed evidence, and revise strategy when needed. |
| Qwen3.5-2B | Route, active milestone, current screen, outstanding steps and action receipts | Supervise execution continuously as observations arrive. Publish a variable-length plan of guarded UI steps with an active index. Keep, replace or hold the plan. On hold, publish the evidence to the already-running 27B. |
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
| Auxiliary action/outcome and WebSTAR indexes | Browser-v2 separately indexes **6,440 executed action/outcome candidates** for transition prediction and **592 WebSTAR recovery candidates** for mistakes and corrections. Inspect the actual action and both frames. Add approved cases to pending, verification and recovery slices. Neither count adds to the primary train split. |
| Instrumented web workflows | Collect real cross-tab transfers, verified saves, reordered controls, loading delays, wrong-record distractors and strategic dead ends. Use resettable non-holdout WebArena apps for independently graded SFT demonstrations and later RL. Consider WorkArena++ reference solutions and validators for compositional tasks if the screenshot interface fits. Reserve distinct templates and seeds for evaluation. |
| Later desktop/cross-app sources | Pinned candidates are nvidia/ProCUA-SFT at `120de7e954f851c2d24399230367f2b01ff815f9` and xlangai/AgentNet at `d76ee50a63fad81cfdbe576416757d7c2091ed50`. Audit selected shards and bounded human traces for browser-to-file-manager and LibreOffice tasks on a resettable Linux snapshot. Consider AgentNet browser examples if a specific web gap remains. Report this coverage separately. |

For example, record an invoice transfer from billing to a CRM. Independently check that the requested record contains the exact source value after reopening. From the same episode, label the strategic route and active milestone at delegation, the guarded local procedure at publication, and the grounded action or factual status at each execution observation. The 4B gets the milestone and action sequence. The grader can inspect the ending. An initial plan label may say “verify persistence after saving” but cannot assert that the write succeeded. Record observed outcomes separately from predictions. A legitimate alternative route can also provide a positive planning example. A successful recording alone establishes neither the unique best strategy nor the demonstrator's private reasoning.

For reproducibility, export source revision, episode and split IDs, observation and action IDs, tab context, causal screenshot, active packet versions, exact-value references, and review provenance. Preserve separate fields for later outcome evidence and the independent verdict. Report usable episodes and windows by source, site, workflow family, split, role and available target. Current approved counts for complete route, plan and recovery mixtures have yet to be established.

### Worked example of asynchronous supervision

For “order a sweater,” assume the user's size, budget and retailer preferences are known. The 27B proposes visiting retailer X, finding qualifying sweaters, comparing candidates and ordering the selection. It marks reaching X's sweater catalog active. The 2B can publish “open X, open Men when the homepage loads, select Sweaters if visible.” The 0.8B sees the entire short plan and operates on the active step against the latest screen.

A loading menu leaves the existing plan valid. A settled page with no Men menu and a visible search box supports a 2B revision. Exhausted eligible stock can invalidate the retailer strategy. The 2B holds the outstanding plan and makes its evidence available to the running 27B. Meanwhile the 27B may prepare the next milestone before a transition finishes. Activation requires evidence that its assumptions hold. No supervisor needs to wait for the 0.8B to decide who owns a surprise.

## 3B.1. Train the executor first

**Executor training scope.** For each proposed fit, identify the supplied active step, the evidence available before acting, and the primitive command or factual status it supervises. For example, the 0.8B grounds “save this record” on the current screen and reports a pending acknowledgement or visible rejection. The 2B decides whether to retry, revise the procedure, wait longer or change the active step. The 27B owns milestones and strategy. A future action chunk may group primitives serving the same active step and request a fresh frame when the next command depends on new evidence. Use full workflows to grade downstream effects. When an imitation target requires a new procedure, supply that procedure as planner guidance or leave the target out of executor training. Record the role check alongside each new candidate’s training objective.

**Paired training and transfer.** In the fixed 120-update comparison from run 10, the control passed 0/36 development cases. Substituting instruction pairs with identical screenshots, bindings and prior receipts raised this to 17/36. Neither checkpoint completed both instructions in any of the 18 pairs. Subsequent checkpoints added paired spatial supervision and presented the goal before the screenshot. Run 15 passed 36/36 on development and 33/36 on its first whole-site confirmation, with both instructions complete in 15/18 pairs. Two confirmation cases committed multiple writes. That panel is retired.

Run 19 uses a learned action selector conditioned on visual features at the previous click. It reached 10/12 on print/ticket, 34/36 on delayed-write development, 46/48 on ordered workflows, 106/108 on familiar individual workflows and 11/12 on chains. All 36 original paired development cases passed. These scores qualified it for independent review.

**Independent review of run 19.** On 24 cases from three separately authored sites, run 19 completed 4/24 versus 1/24 for run 10. Both scored 0/12 complete instruction pairs. First correct targets were 5/24 versus 8/24. Exact single writes were 4/24 versus 2/24, observed correct acknowledgements before completion were 4/24 versus 1/24, and cases with multiple committed writes fell from 13 to 1. All 24 scripted references passed and every reset matched. This panel is retired. The traces are in the Port-au-Prince checkout at `.context/reviewer-eval/paired19-conditional-results.json`.

For the next comparison, vary how a record label identifies its control, include repeated button labels, and distinguish selection from commitment. Match goal pairs on pixels, bindings and receipts. Train on owned training sites and reviewed public examples, select on separate development structures, and confirm on a fresh set of entire sites. Continue to grade first target, exact durable write, observed acknowledgement, duplicate writes and verified completion separately.

Use supplied, reviewed plans. Start with click grounding and exact typing. Add multi-action steps, multi-step plans, step advancement, loading states, missing targets and visually similar distractors. Vary the active step on the same screenshot. Supervise action kind, validated point or exact-value reference, and observable execution status. Mask missing or ambiguous targets. Score each behavior independently on held-out examples and end-to-end executions under supplied plans. Pursue broad accuracy without a fixed percentage gate.

**Learning signal and deliverable.** A click example teaches the mapping from a semantic instruction to a visible target. Two examples with the same screen and different active steps test whether the executor uses its instructions. A pending Save with a receipt teaches it to avoid issuing a duplicate click. Reopening the record supplies separate evidence of persistence. Export a reloadable checkpoint and held-out counts and errors by behavior. The 4B and 2B can use these same workflows without sharing this model's target labels. The [executor handoff](executor-training-handoff.md) gives the optimizer recipe, audit procedure and sizing calculation.

## 3B.2. Train the 4B in parallel when resources permit

Use the same reviewed routes, milestones and workflows. Train next-action and execution decisions directly from screenshots and milestone context. Withhold the local short plan from the input so the 4B learns its own procedure. Include delays and recovery on the same task distribution as the three-model arm.

**Why train this branch separately.** For “reach the sweater catalog,” supervise the next action when a category menu is present and when only search is available. A successful trajectory teaches the 4B which procedure to choose and how to ground it. Use identical route constraints, screens, receipts and final-state checks across arms. The 4B can start under supplied milestones before 27B adaptation or 2B training. Save a standalone checkpoint and establish its supplied-guidance performance before connecting the learned publisher.

## 3B.3. Train the 2B local planner in three stages

**Human review and stop points.** Stages 1 and 2 use offline workflows and can proceed while the executor trains. Stage 3 requires a frozen trained 0.8B. At the end of **each** stage, save the checkpoint or evaluated checkpoint ID, data split and judge versions, metrics, representative successes and failures, and open decisions. Send J.D. the evidence and stop. Wait for explicit approval before beginning the next stage. At Stage 3 completion, stop for final review. The judge reviews below are additional pauses within their respective stages.

### Stage 1 — Write executable plans

Split complete workflows by workflow or template before sampling decisions. Start with the indexed browser demonstrations. At each decision point a teacher sees only the available history, supplied milestone, values, and current screen. It proposes a plan with grounded steps and observable guards. In a separate pass, match its steps to the recorded actions to locate the next decision point. Record plausible alternatives that the demonstration did not execute separately. Trace alignment establishes coverage of the recording, not route optimality.

Validate schema, references and observation provenance deterministically. An independent multimodal judge sees only the decision-time input and proposed plan and decides whether the executor could use it as written. Repair and re-review flawed candidates or omit them. **Before bulk labeling or fitting, pause for J.D. to inspect the Stage 1 judge.** Provide representative accepts, rejects and repairs, including short and long plans, plus false accepts and false rejects against human-labeled examples. Wait for J.D. to approve the judge.

Supervised fine-tuning (SFT) uses the accepted plan as the target and learns content and length together. Preserve naturally longer targets. The current three-position head and schema enforce a pilot cap of three. Support longer targets through training and inference before fitting them. Evaluate held-out plans for target, value, guard and stopping errors. Stop for Stage 1 checkpoint review.

### Stage 2 — Keep, replace or hold

Sample both the initial plan before the first action and intermediate decisions with actions already in flight. Include unchanged plans, recoverable failures, missing prerequisites and viable competing routes. Given the visible state, active plan/index and receipts, label keep, replace or hold. For replace, supply a usable revised plan. Compare expected time remaining to verified completion, including switching, waits and retries. Mark measured comparisons separately from estimated preferences.

**J.D. authors the Stage 2 gold labels.** Prepare an unlabeled review set with decision-time evidence, including ambiguous route choices. Allow ties or insufficient evidence for route rankings. Reserve whole workflows for blind evaluation. Pause for J.D.'s labels. Calibrate the judge on the calibration portion, freeze it, and report blind per-class errors, needless switches, missed replacements, missed holds, and replacement quality. Obtain J.D.'s approval before using the judge to label the larger training pool. Keep blind human labels out of fitting. Continue SFT on dispositions and replacement plans, retaining Stage 1 examples. Grade the 2B on held-out human labels and recheck plan writing. Stop for Stage 2 checkpoint review.

### Stage 3 — Execute with the frozen 0.8B

Compare reviewed guidance, the Stage 1 planner called at plan boundaries, and the Stage 2 planner supervising in flight. Use matched resets, milestones, and the same frozen executor. Measure wall-clock time through independently verified task completion, including waiting, retries and planner calls. Report completion rate and failures alongside timing. Compare alternative routes and plan lengths on matched workflows. Attribute failures to plan writing, supervision, or executor grounding using reviewed-plan reruns. Stop for final human review before any follow-on training.

Build 2B supervision with the same history builder used by the deployed planner. At each plan publication or revision, replay the screenshots, issued-action receipts, pending operations, route version and active step that were available at that instant. Apply the runtime frame-selection and truncation policy before serializing each training input. Use later state only for grading. Check that offline replay and the live planner produce the same input from the same trace prefix. Lumine 2 used recent consecutive observations and sparse earlier episodes in both reasoning training and deployment. Its GUI comparison also illustrates why grounding and completion need separate scores: first-click accuracy among episodes with a click rose from 50% to 100% between its three-epoch generalist and five-epoch reasoning models, while overall success rose from 72% to 76%. These are different checkpoints and denominators. [Lumine 2, Table 3 and inference-aligned sequence construction](https://arxiv.org/pdf/2612.02332)

For a matched Save pair, keep the record, intended value, plan, last issued click and pre-Save screen fixed. A pending acknowledgement calls for keeping the verification step and waiting without another write. On a visible validation failure, supervise replacing the failed step with a feasible correction, or holding if a prerequisite is missing. Grade the 2B's generated plans through the same frozen 0.8B on paired resets. Record first correct target, exact persisted value, acknowledgement observed before completion, duplicate commits and verified milestone completion separately.

For interruption recovery, hold the current screenshot, explicit task state, receipts and frozen executor fixed. Compare the deployed state alone with that state plus one earlier screenshot selected causally by a runtime-available rule, such as the last verified record immediately before the interruption. Match training and inference representation in each arm. Report paired recoveries and regressions, wrong-record or duplicate writes, latency and added visual tokens.

From reviewed routes and active milestones, teach variable-length procedures, observable guards and expected results. Use hand-authored plans, reference scripts and reviewed candidates. Include examples during execution where a still-valid plan can continue, a different procedure can achieve the same milestone, or a strategic obstacle warrants holding the plan.

Primarily grade generated plans by running them with a fixed trained 0.8B and independently checking milestone progress. Terra can critique ambiguity. On matched resets, compare failed generated plans with reviewed alternatives. Inspect executor or verifier failures when both fail. Keep alternative procedures that work. Favor coverage across unfamiliar interfaces over polishing familiar examples.

**How feedback changes SFT.** Generate plans from the observation available at publication. One step is appropriate when a subsequent decision depends on an unknown result. Execute the generated steps in resettable workflows. If reviewed wording rescues a failed milestone with the same 0.8B checkpoint, inspect the specific missing guard, target or value and add an accepted or corrected plan as an SFT target. If both variants fail, check coordinates, executor interpretation and environment grading before changing the planner. If an alternative procedure succeeds, retain it. Track milestone successes per attempt, plan length, revisions and where execution diverged. Terra can suggest a correction. The trained executor's ability to use it determines its practical value. This stage prepares a competent, general local planner for later improvement.

## 3B.4. Train continuity across plan boundaries

Keep supplying reviewed strategic guidance. Run sequences where the first plan finishes, becomes invalid, or must be held. For a missing category link the 2B can switch to site search. If eligible inventory is exhausted, it holds execution and publishes the evidence. Use observed mistakes for targeted corrective SFT at the responsible layer. Compare supervision during execution with waking the planner only after a stall on matched cases. Track recovery time, verified progress and added compute.

**Counterfactual diagnostic.** Restore the same starting state and inject the same delay or UI change. Compare ongoing observation by the 2B with waiting until the existing plan stalls. Measure elapsed time from visible divergence to verified forward progress, extra actions and GPU time. Include unchanged screens where a needless revision would waste compute. This tests whether asynchronous supervision pays for itself and supplies targeted SFT corrections without assigning a single correct route to every screenshot.

### Decision-tree stress cases

Use paired resets with the same task, user constraints, checkpoint and UI history up to the branch. Record the first diverging observation, the active plan/version, action dispatched, receipt, final state and time to verified progress. The response column is a hypothesis about the lowest-cost correct behavior. Give another procedure full credit when it achieves the verified goal. Establish optimality only within the alternatives actually measured.

| Branch and observable evidence | Expected behavior and responsibility | Counterfactual and independent check |
| --- | --- | --- |
| Men menu opens normally, opens late, or never opens | After the click the 0.8B reports pending. The 2B keeps the plan through a transient delay. On a persistent stall it inspects fresh evidence and can replace the procedure with search. | Compare keep, revise immediately and revise after a stall across delay lengths. Count duplicate clicks, wasted waits and time to the catalog. A timeout alone does not prove the retailer lacks stock. |
| A settled homepage lacks Men but has search | The 0.8B reports target absent. The 2B observes the page independently and publishes a search procedure under the same milestone. | Compare local revision, waiting for strategic revision, and the 4B acting directly. Verify the correct catalog and count round-trip time. The 4B may win here. |
| First sweater is unavailable versus every eligible option exhausted | One unavailable item warrants searching other candidates. With evidence that X cannot meet the constraints, the 2B holds its plan. The 27B can revise the retailer if permitted by the request. If X was mandatory, preserve that constraint and report the blocker. | Seed available stock deeper in the list, then repeat with none. The grader checks size, price and retailer constraint. Count premature abandonment and futile extra actions. |
| Results appear, remain pending, or return an error just as the 27B prepares filtering | Prepare the next milestone while the search runs. Activate on confirmed relevant results. Retire speculative instructions if the search fails. | Compare early preparation with preparation after confirmation. Measure saved idle time, spurious actions and extra GPU time, including recovery on the error branch. |
| Save clicked twice, or clicked once with a delayed acknowledgement | Keep one action in flight. On a pending screen the 0.8B emits a factual status. The 2B retains the verification step. The 27B advances after the required record/value is verified. | Count actual writes and reopen the record. A toast alone is insufficient for a persistence task. Repeat with a validation error and check that the 2B changes procedure. |
| Same-looking CRM screen after a record switch versus an unrelated UI repaint | Recheck the entity and source-value reference at dispatch. Withdraw stale guidance on the wrong record. Permit compatible guidance after an irrelevant repaint. | Reset to each record with identical field labels. Inspect both records and the exact stored value. Count wrong-record writes and needless withdrawals. |
| A newer plan arrives while an old action is in flight | A hold closes the old plan to new dispatches. Accept its outstanding receipt once and attribute it to its issuing version. The new plan must respect any resulting state change. | Reverse delivery order, replay the receipt twice, and delay the retired plan. Assert a single outstanding action across versions, zero stale dispatches and no advancement from an old receipt. |
| Correct target and distractor are both visible | The 0.8B grounds the active instruction. No layer should infer success from a syntactically valid coordinate. | Swap the active instruction on the same screenshot. Score the clicked target and resulting state independently. Replay a reviewed plan with the same executor to distinguish grounding from ambiguous instructions. |

**Where the design could struggle.** Imagine the page looks identical while it is loading and after it has stalled. From one screenshot, none of the models can reliably tell which happened. The last action, elapsed time and a fresh observation let the 2B decide whether to keep waiting or try another route through the site. A second problem is two plans crossing in transit: the old click may already have happened when a replacement arrives. The runtime must record what actually happened before the 0.8B executes another click.

Even if every model makes a sensible decision, the hierarchy can lose. If menus keep changing after each click, the 2B may only get one usable step ahead. The 4B could see the new screen and act directly while the three-model stack waits for a replacement step. On a stable form, one short plan might cover several actions and the 27B could prepare the next milestone during the save. Sharing one GPU could erase that advantage if the supervisors slow the executor. These are design hypotheses.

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

### Final asynchronous memory ablation

Run the decisive three-way comparison on the final integrated 0.8B, 2B and 27B stack. Keep all three paths asynchronous in every arm. Use common starting checkpoints, the same executor and matched workflow data. Fit memory-specific components on matched supervision and budgets, using each arm's deployed input format.

| Arm | Memory across decisions |
| --- | --- |
| Normal context | Append screenshots and receipts chronologically. Evict the oldest turns at the context limit. |
| Task and progress vectors | Carry learned state and update it from the previous state, new observation and action receipt. Preserve access to the original goal and exact values. |
| Episodic context | Keep recent turns from the current execution segment plus earlier boundary episodes. At a plan publication or replacement, verified milestone advance, or interruption recovery, retain the available observation, decision and associated receipt, then start a new recent segment. This adapts [Lumine 2's SASH](https://arxiv.org/pdf/2612.02332#page=11) to browser workflows. |

Define the memory interface before final training. During development, limit this work to interface checks. Replay the same versioned observation, plan and receipt stream through each arm. Check input parity between training-time replay and deployment, causal episode selection, and state resets. The full-stack performance comparison belongs after integration.

On matched held-out workflows, hold visual preprocessing, the asynchronous scheduler, guidance timing policy and serving hardware fixed. Report verified completion by deadline, full-workflow p50 and p95, executor time blocked on guidance, and total GPU time per verified success across all three paths. Include failures, stale guidance and incorrect completion. Use the same token ceiling for the two context-window arms and report actual input sizes for each arm.

## Resources and later evaluation

Set aside **$250 of the $475 Stage 3 budget for post-SFT RL** as a proposed floor. That leaves $225 for preparation, SFT, integration and development selection. RL pays for repeated attempts, failures, comparison runs and weight updates. Its actual cost is still unknown. The program also budgets $100 for reruns/storage and $175 for Stage 4 evaluation.

| Stage 3 use | Working ceiling |
| --- | ---: |
| 3A data, teacher collection and preflight | $30 |
| 3B all small-model SFT, including 0.8B | $95 |
| 3C strategic publisher SFT | $40 |
| 3D structured integration | $30 |
| 3E paired development selection | $30 |
| Post-SFT RL rollouts, matched comparison and updates | $250 |
| **Total** | **$475** |

The extra $100 comes from $20 less for preparation, $30 less for 27B tuning, $20 less for integration and $30 less for development selection. The $95 covers all small-model SFT. Check actual spend and outstanding jobs before using these planning figures. If the remaining grant cannot cover the plan, show the shortfall. Inspect the first 27B checkpoint before buying more tuning, report any development comparison the reduced budget cannot support, and carry unused funds into RL.

Later, select between stacks on 24 paired development workflows and compare the selected stack with stock 27B on the frozen 40. Keep final evaluation separate from this training assignment.

Keep a run-level record of the approved data hashes and per-role window counts, model and code revisions, optimizer and resume state, data order and seed, actual GPU hours, elapsed time and spend. Time data preparation, updates, validation and checkpoint I/O separately. No per-role wall-time estimate or executor-only spending allocation is established. The integrated fit check belongs to integration and does not block standalone executor work.

## Post-SFT RL priorities

Use the reserved budget to improve decisions whose value becomes clear only after execution. Start from reloadable SFT checkpoints and independent application-state graders. Collect reset seeds, actions, plan versions, receipts, final state, GPU time and cost for failures as well as successes. Calibrate graders with known correct and incorrect outcomes, including duplicate writes, wrong records and false completion.

Start with the 4B's local decisions and the 0.8B's execution timing and factual step-completion decisions under correct supplied guidance. Freeze click grounding and the strategic publisher. The 2B continues to own keep/replace/hold. If paired evidence points to local planning as the bottleneck, compare 2B planner RL under supplied milestones with its 0.8B executor frozen. Attribute reward at the plan boundary to verified segment progress and track full workflow success. This sequencing leaves room to pursue the branch the observed failures support.

Compare frozen SFT, supervised replay of verified successes, and RL from the same initialization on matched tasks, reset seeds and rollout budgets. To size the comparison, subtract update and setup costs from the RL allocation, then divide the remainder by the measured cost of one matched set of attempts across the three arms. Include failures and resets. If $250 buys too few attempts, estimate the additional funds needed before scaling.

## Learned action chunks and speculative decoding

The native 0.8B single-action policy in the Canberra training checkout owns the baseline. Freeze its adapter, inference code, data manifest and evaluation receipts when the same checkpoint passes the independent confirmation and retention criteria. On 24 sealed cases across three unseen site families require at least 18 verified completions, at least 4/8 per family, 9/12 complete instruction pairs and zero cases with duplicate committed writes. Retain at least 44/48 ordered workflows, 104/108 familiar cases and 10/12 chains. Reserve whole sites outside training and selection. Retire a confirmation panel once it informs tuning.

<!-- singleton-scores-start -->
### Native singleton results

The structural development panel has 36 live cases from three sites and 18 matched instruction pairs. A verified case requires exactly one requested durable write and observed acknowledgement before completion. Retention counts are ordered workflows out of 48, familiar workflows out of 108, and chains out of 12.

| Checkpoint | First correct | Verified | Complete pairs | Multiple writes | Retention |
|---|---:|---:|---:|---:|---|
| paired19-conditional | 13/36 | 0/36 | 0/18 | 0/36 | 46/48, 106/108, 11/12 |
| structural20-pairs | 21/36 | 18/36 | 5/18 | 0/36 | Unmeasured |
| structural21-labels | 21/36 | 18/36 | 6/18 | 0/36 | Unmeasured |
| structural22-recovery | 19/36 | 15/36 | 5/18 | 0/36 | Unmeasured |
| structural23-live | 18/36 | 17/36 | 4/18 | 0/36 | Unmeasured |
| structural24-controls | 21/36 | 22/36 | 9/18 | 0/36 | 35/48, 88/108, 11/12 |
| structural25-anchor | 14/36 | 9/36 | 1/18 | 0/36 | 45/48, 107/108, 11/12 |
| structural26-routed | 27/36 | 20/36 | 5/18 | 0/36 | 46/48, 106/108, 11/12 |
| structural27-feedback | 26/36 | 21/36 | 6/18 | 0/36 | 45/48, 105/108, 11/12 |
| structural28-roles-gate | 27/36 | 25/36 | 9/18 | 0/36 | Unmeasured |
| structural28-roles | 29/36 | 27/36 | 11/18 | 0/36 | 45/48, 104/108, 11/12 |
| structural29-phase | 29/36 | 27/36 | 11/18 | 0/36 | 45/48, 104/108, 11/12 |
| structural30-swaps | 28/36 | 27/36 | 11/18 | 0/36 | Unmeasured |
| structural31-stepstatus | 27/36 | 20/36 | 9/18 | 0/36 | 0/48, 51/108, 0/12 |
| structural32-identity | 29/36 | 27/36 | 11/18 | 0/36 | 45/48, 104/108, 11/12 |
| structural33-evidence | 29/36 | 27/36 | 11/18 | 0/36 | 45/48, 104/108, 11/12 |
| structural34-upper-vision | 28/36 | 26/36 | 10/18 | 0/36 | 46/48, 108/108, 11/12 |

On these same development resets, the upstream plan now supplies the current step. Each intermediate completion requires the requested selection to be visible. The scripted reference completed 36/36. Compare later fits with their parents under this same contract.

| Checkpoint | First correct | Exact write | Final acknowledgement | Verified | Complete pairs | False intermediate completion | Multiple writes |
|---|---:|---:|---:|---:|---:|---:|---:|
| goal-browser-h200-10-focus-resumed | 1/36 | 0/36 | 0/36 | 0/36 | 0/18 | 11/36 | 3/36 |
| paired19-conditional | 16/36 | 4/36 | 1/36 | 1/36 | 0/18 | 3/36 | 1/36 |
| structural28-roles | 31/36 | 13/36 | 15/36 | 12/36 | 5/18 | 17/36 | 21/36 |
| structural31-indexed | 30/36 | 24/36 | 24/36 | 24/36 | 9/18 | 6/36 | 0/36 |
| structural31-stepstatus | 30/36 | 24/36 | 24/36 | 24/36 | 9/18 | 6/36 | 0/36 |
| structural32-identity | 30/36 | 28/36 | 28/36 | 28/36 | 12/18 | 6/36 | 0/36 |
| structural33-evidence | 32/36 | 30/36 | 30/36 | 30/36 | 13/18 | 4/36 | 0/36 |
| structural34-upper-vision | 31/36 | 25/36 | 25/36 | 25/36 | 10/18 | 6/36 | 0/36 |

The first confirmation of checkpoint 15 yielded 33/36 completions, 15/18 complete pairs and two cases with repeated writes. On the separate 24-case confirmation of checkpoint 19, run 10 completed 1/24 and checkpoint 19 completed 4/24, with 0/12 complete pairs for each. Multiple-write cases fell from 13 to one. Both panels were retired after review.

Run 30's 753 click targets carried a goal, bindings and the previous receipt. Of 80 follow-up commit labels under the original transaction goal, four were skipped by the frozen action selector. The other 76 were available to train the pointer without a supplied active commit step. Keep run 30 as a diagnostic. Require each later fit to identify its supplied step and demonstrate equivalent runtime guidance, including the planner's ownership of retries and step changes.

Schedule a new singleton fit only when paired browser traces identify an executor error, a concrete intervention and an affordable matched comparison. Stop fitting and release remaining funds when those conditions fail. Once a candidate clears guided development (27/36, 6/12 per family, 14/18 pairs and zero duplicate writes) and retention, send its frozen adapter to the independent reviewer. Independent promotion requires 18/24, 4/8 per family, 9/12 pairs, zero duplicate writes and retention of 44/48, 104/108 and 10/12. A pass freezes singleton fitting and releases remaining funds for learned same-step chunks ending in `request_frame`, followed by three-token MTP verification and measured end-to-end latency for a selected chunk policy. All phases share one $70 lifetime budget.

The user has closed open-ended singleton training. The final authorized candidate adapts only the last visual block. Its fit and assessments are capped together at $2.96. Reserve $0.30 for independent review and $8.00 for post-promotion work, comprising $4.00 for the initial entry-fixture chunk and three-token MTP comparison and $4.00 for a separately costed conditional follow-up. All other headroom remains uncommitted. After the final candidate, select or stop and record the remaining funds.

Singleton training is closed. Freeze run 33 for diagnostic use: 30/36 guided workflows (6/12, 12/12, 12/12), 13/18 complete pairs, zero duplicate writes and retention of 45/48, 104/108 and 11/12. It missed the 14-pair selection floor. The final upper-vision trial scored 25/36 and 10/18 and lost five cases. On Django Admin, the reference passed 24/24, while frozen 33 and the final adapter off and on each passed 0/24. The enabled adapter wrote three records when only Osprey was requested, two excess writes. All 72 learned initial frames and decision states matched the sealed references. Seven post-rollout reloads failed per arm, and SQLite ledgers covered all cases. The independent promotion panel and final benchmark remain untouched. Learned chunks and MTP stay gated. Six final paid jobs cost $0.99776311. At 07:55 UTC $37.83205153 was posted against the $70 lifetime cap, $0.48336392 held for possible billing tails, $8.30 protected and $23.38458455 uncommitted. Modal had zero live apps, tasks or containers, and local study runners finished.

Metered lifetime spend at 2026-12-03 07:55:26 UTC was $37.83 of $70. The receipt index records the full adapter and evaluation hashes, denominators, independent scores and failed jobs. [Singleton evidence](evidence/executor-singleton.json)
<!-- singleton-scores-end -->

### Reopened executor campaign, December 3

The user reopened single-action training after run 34. Run 33 remains the reference checkpoint. The $70 lifetime ceiling, $8 post-promotion reserve, independent confirmation, and existing accuracy thresholds continue to apply. All new fits use the active instruction, bindings, current screenshot, and prior receipt. Selection uses the frozen guided browser suite.

| Run | Training change | Guided workflows | Complete pairs | Multiple writes | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| 35 | Continued run 33's evidence readout with a margin between alternative actions on matched screens. 320 updates on 1,738 decisions. | 31/36 | 13/18 | 0/36 | Below the 14-pair floor. Gained one workflow and retained all 30 prior successes. |
| 36 | Same objective and optimizer as 35. Used 128 verified native form episodes, matched active-index examples and replay, yielding 1,619 decisions. | 29/36 | 12/18 | 0/36 | Below the pair and per-family floors. Lost two workflows against 35. |
| 37 | Adapted 61,440 parameters in the last two full-attention language blocks on the run-36 manifest. 280 updates. | 22/36 | 10/18 | 3/36 | Ten cases ended without a write. Three produced 23 excess writes in total. Rejected. |
| 38 | Trained a status head on the active instruction after Qwen had processed the screenshot. Froze run 35’s backbone and click positions. | 31/36 | 13/18 | 0/36 | All 31 successes matched run 35. Django opening verification improved from 0/24 to 24/24. |
| 39 | Added 560 verified decisions spanning displayed operations, changes in selection and acknowledged writes. Used the run-38 readout design on a frozen run-35 parent. | 31/36 | 13/18 | 0/36 | Identical case outcomes to 38. Verified 24/24 Django opening actions. |
| 40 | Combined Qwen’s native first action-token scores with the frozen run-35 action scores. | 23/36 | 10/18 | 0/36 | Correct first targets fell from 34/36 to 27/36. Django opening verification scored 0/24. |
| 41 | Jointly trained continuous click location and status on 3,255 decisions. The 288 new workflows included master checkboxes and 636 matched name substitutions. | 23/36 | 7/18 | 0/36 | Rejected on guided selection. On identical Django teacher states, the exact checkbox hit rate rose from 0/24 for 38 to 5/24. |
| 42 | Calibrated trust between run 39’s frozen action predictors on 716 fresh decisions, reserving 318 decisions for validation. | 31/36 | 13/18 | 0/36 | Correct intermediate selection signals rose from 21/24 to 23/24. Four workflows still ended before the write. |
| 43 | Trained two selectors on disagreements between run 39’s action predictors. Included 120 Flask-Admin workflows with verified SQLite writes. | 31/36 | 13/18 | 0/36 | Both selectors reproduced the incumbent’s action-type accuracy in every calibration domain. The browser result matched run 39. |
| 44 | Trained a completion verifier on 2,391 decisions, including 144 workflows with independently checked durable writes. | 7/36 | 1/18 | 21/36 | Rejected. The model produced 54 excess writes. Inventory action accuracy improved from 81/112 to 87/112, while Flask-Admin stayed at 69/110. |
| 45 | Asked the same 0.8B a second visual question about completion. Trained on 2,885 decisions with matched changes in either the goal or the screenshot. Calibration selected equal weighting of original and visual-question log odds. | 34/36 | 16/18 | 0/36 | Qualified for retention with 10/12 listening, 12/12 roster and 12/12 holdings workflows. All 23 intermediate completion signals matched the requested visible selection. |
| 46 | Trained a verifier on 1,064 arrivals at a new planner step. It can correct an immediate completion signal when the screenshot and the newly supplied instruction call for an action. | 35/36 | 17/18 | 0/36 | On the retired transfer panel it completed 9/24 and 2/12 pairs. Seven field-service cases produced 49 excess writes. Fresh independent confirmation stayed sealed. |
| 47 | Trained a visual readout to locate pending and acknowledged status after a click or wait. Its training set included 192 newly verified workflows. | 35/36 | 17/18 | 0/36 | Every retired-panel action matched run 46. It completed 9/24 and made 49 excess writes across seven cases. On held-out training layouts it had corrected all 53 pending-state clicks across inventory, permits and work orders. The fresh confirmation set stayed sealed. |
| 48 | Calibrated a second answer from the same checkpoint before a repeat click. It receives the identical screenshot, binding, active instruction and previous action. A predicted wait can interrupt the click. | 32/36 | 14/18 | 0/36 | Retired sites reached 16/24 and 6/12 pairs. All eight field-service visits completed with exactly one write, up from one. Excursions scored 2/8 and invoices 6/8. Three guided cases kept waiting after an explicit rejection. Qualified for retention. |
| 49 | Trained a finer pointer on 1,844 verified click targets, including 190 pairs with different instructions on the same screenshot. | 33/36 | 15/18 | 0/36 | All 36 first actions and 24 intermediate decisions were correct. The retired panels scored 17/24 and 10/24. Six theatre cases produced 18 excess writes. Django Admin heading verification held at 24/24 and the requested checkbox improved from 0/24 to 16/24 on teacher-supplied second steps. |
| 50 | Trained the native 0.8B to classify visible message lines and match confirmations to requested records across 2,461 screenshots. | 35/36 | 17/18 | 0/36 | All 36 wrote the requested record exactly once. One continued waiting after its confirmation appeared. Retired panels scored 17/24 and 14/24. Waiting for a receipt recovered four archive workflows. Six theatre cases still produced 18 excess writes. The next independent panel stayed sealed. |
| 51 | Used the native 0.8B to transcribe visible labels and bind repeated buttons to a requested record. Calibration used 428 first-click examples. On held-out paired training layouts, exact hits rose from 41/56 to 51/56 and both targets were correct on 23/28 pairs, up from 16/28. | 35/36 | 17/18 | 0/36 | Both retired panels reached 18/24 and 8/12 pairs. The archive and equipment locker each passed 8/8. Six theatre cases still repeated writes after a receipt. Fresh confirmation stayed sealed. |
| 52 | Trained separate decisions for whether a write completed and whether its receipt confirms the requested record. The 1,208 examples included 240 requests paired with a receipt for another visible record. | 35/36 | 17/18 | 0/36 | The retired panels reached 18/24 and 22/24, with 8/12 and 10/12 pairs. On the latter all 24 wrote the correct record exactly once. Two theatre cases kept waiting after confirmation. The six prior duplicate cases and all 18 excess writes were eliminated. Qualified for retention. |

Run 52 passed retention with 45/48 ordered workflows, 104/108 familiar cases and 11/12 chains. The frozen adapter digest is `125684bc24b2a8d0db522e12860aedb7a5dcc8bb9382e773ea064525938f992d`. The inference source manifest digest is `dfeddb1f841020b15c43e82a949944e2775d4df63a6efc020505d09c90eb3a17`. The fourth independent review uses the cases sealed before run 49.

**Run 52 passed independent review and single-action training is complete for the supplied-plan executor.** It completed 23/24 workflows and 11/12 paired requests with zero duplicate writes. Greenhouse admissions scored 8/8, sailing manifests 7/8 and the ceramics studio 8/8. On the missed sailing case it cleared North Wind when Mistral was requested. The scripted reference scored 24/24. Earlier checkpoints 10 and 19 completed 0/24 and 4/24 on the same resets. Given only the overall objective, run 52 completed 4/24 and one of 12 pairs, with zero duplicate writes.

The release bundles the adapter, frozen inference code, training manifest and review receipts. Its archive SHA-256 is `61bb612069210dc8bb68ee1fb7c3b1ee9ba6a052d13065188a37344ab42f1b9d`. The shared campaign had metered $51.87 of $70 at closeout, with $2.04 held for possible billing tails and $8 reserved for the next phase. Modal reported zero active apps and containers. The next phase can use run 52 as its single-action reference. [Promotion and evidence](evidence/executor-resumed.json)

On a separate two-choice Django Admin reset, runs 50 and 52 each completed 0/2 workflows. SQLite recorded no writes across the four attempts. Run 50 correctly clicked the requested first checkbox in each workflow, then kept toggling the selection.

Run 48 retained 45/48 ordered workflows, 104/108 familiar cases and 11/12 chains. On the separate Django Admin diagnostic it correctly verified the initial heading on 24/24 screenshots and hit the requested checkbox on 0/24 teacher-supplied second steps. Its adapter and inference code were frozen for fresh independent confirmation. The first launcher exited before Modal created an app. Removing its unsupported generator retry argument preserved the original site code, cases, reference trajectories, grading code and checkpoint hashes.

Run 48 failed that independent review. Under supplied plans it completed 9/24 workflows, 3/12 pairs and made duplicate writes in six cases. Print archive scored 0/8, equipment locker 7/8 and theatre callboard 2/8. Five archive clicks missed the requested control. The other three archive cases reported completion during the pending write. Six theatre cases issued another write after a receipt appeared. Runs 10 and 19 completed 0/24 and 1/24 on the same resets. With only the overall objective, run 48 completed 8/24, zero pairs and made zero duplicate writes. Both scripted references completed 24/24. The panel was retired. A fourth set of three new site families passed both scripted references and was sealed before the next fit.

Run 45 passed retention with 45/48 ordered workflows, 104/108 familiar cases and 11/12 chains. The adapter digest is `6c39905832d594f80c21b1dd3d04af0d4e829ead85b865d024683aa59860462f`. The frozen inference source manifest is `4193357bbca64483b0e1cdfc19ac1f1d139064b43621e48dde7b09e21fa96094`. Compared with run 42, run 45 gained three exact listening workflows and retained all 31 prior successes. On a separate Django Admin diagnostic it scored 0/24 opening verification decisions and 0/2 full workflows on the first paired reset. Both SQLite ledgers were empty.

Run 45 failed independent confirmation. Under supplied steps it hit the first target in 19/24 cases, completed 7/24 workflows and 2/12 pairs, and made duplicate writes in seven cases. Runs 10 and 19 completed 0/24 and 6/24 on the same resets. Run 45 scored 1/8 field-service visits, 0/8 excursions and 6/8 invoice deliveries. With only the overall objective it completed 14/24 and 7/12 pairs with zero duplicate writes. The separate published-plan diagnostic scored 17/40. The second confirmation panel is retired and available for development regression. Before the next fit, both scripted protocols passed 24/24 on a fresh, sealed set of three whole sites.

Run 38 finished 0/24 Django workflows despite correct opening verification in 24/24. Three cases wrote all three rows and 21 made no write. Run 41 retained 24/24 opening verifications. Its checkbox-only replay supplies the correct preceding step and measures the first point against the intended checkbox.

Run 35 scored 7/12 on listening, 12/12 on roster and 12/12 on holdings. Three workflows advanced without the requested selection and two ended without a durable write. On the 24 saved initial Django Admin screens it clicked in every case. The scripted reference reported the visibly displayed operation without clicking. That comparison measures only the first action. The checkpoint digest is `de2edfecf4fb14c0725f2f69e2944fedc55ae8dfd4c2421579d2d946356f9942`. Run 36 obtained 35/36 correct first targets and 29/36 exact writes. Four cases ended without a durable write, three advanced without the requested selection, and 0/24 Django initial verification actions were correct. [Resumed campaign receipts](evidence/executor-resumed.json)

1. After promotion, freeze the qualifying singleton and derive chunk demonstrations from verified training trajectories. Condition on the initial frame, active plan, bindings and prior receipt. Serialize one or more primitive commands followed by an explicit request for a new frame. Use singleton examples for observation-dependent transitions, including menus, loading and write acknowledgements. Include positive multi-command examples such as focus plus exact typing. Check every argument was available at chunk start. Split by site before deriving windows.
2. Train the native executor to emit variable-length chunks. During rollout consume the predicted sequence in order, interrupt on errors, changed plan or cancellation, and require a fresh observation before declaring a write successful. Retain singleton execution as the matched control. Record chunk lengths, observations, elapsed time, first target, exact writes, duplicate writes and independently verified completion on identical resets. Compare observations and latency on jointly successful cases and report failures for each arm.
3. After chunk quality is established, train a three-token multi-token prediction draft head on the causal action-token policy. Verify proposed tokens against that same policy, accept the matching prefix, correct at the first mismatch, and stop at the frame boundary. Compare greedy and speculative decoding of the same checkpoint for token parity, accepted tokens per verification pass, end-to-end latency and verified browser outcomes on matched hardware.
4. Update this section on GitHub at each scored checkpoint, selection, confirmation, failure, budget stop and phase transition. Record checkpoint and evaluator hashes, denominators, source receipt, decision and next action. The training-plan tab owns ongoing single-action results and sends promotion evidence to the action-chunk tab. The training-plan tab owns all paid scheduling and notifies the action-chunk tab at independent promotion or a budget stop. The revised shared lifetime maximum is $70 total across prior spend, outstanding commitments, and future singleton, review, chunk and MTP work. Paid chunk or MTP dispatch requires independent singleton promotion and a frozen checkpoint.

#### Training complete commands across interfaces

Resume from frozen run 52 with the 2B supplying the active step. Collect the same operation across different sites, including native dropdowns, custom menus and pages with competing controls. Pair instructions that change the requested field or value on identical pixels. Include already-satisfied requests. Assign entire sites to development or training before collection and keep the independent confirmation sites sealed.

Teach the complete command the deployed executor must issue. For an upload, supervise the action, a point inside the intended input and the requested file binding. Constrain decoding to the command schema while leaving target and argument choice to the model. Grade by issuing the command in a fresh browser and checking the requested file persisted. For selection, verify the requested value on the requested field. Record malformed commands, misses, wrong values and duplicate writes separately.

Run the learner on training sites with the supplied step active. Capture the screen and receipt after its own correct actions and misses, including a menu that opened and one that stayed closed. Label and replay the next correct command from each observed state. Keep future screenshots and grader state out of model inputs. Mix these corrections with familiar replay. Compare early and final checkpoints with run 52 on held-out sites, reporting workflows requiring a change separately from already-satisfied ones, alongside familiar retention.

### Chunk implementation and verification

The first implementation keeps the frozen native policy responsible for the first command. A separately loaded copy of its backbone and adapter learns a causal suffix conditioned on that command, the same screenshot, goal, bindings and receipt. The suffix can immediately request a frame or append commands, up to six total. Malformed suffixes fall back to the first command. A terminal decision consumes its own observation. This design uses additional model memory and a second encoding of the initial screenshot. Measure these costs against the saved observations before considering promotion.

The executable readiness check reproduced the retired run-19 outcome directly from its checkpoint and both receipts, rejecting training before loading a model. A scripted Chromium comparison on entry seeds 812033 and 812034 verified both workflows under both schedules. Grouping focus and bound typing reduced decision observations from eight to seven on each reset, with one submitted write in all four episodes. These seeds are development fixtures. Learned quality, token parity on a real checkpoint, and GPU speedup remain unmeasured.

Use the training checkout containing the native goal policy on PYTHONPATH alongside this checkout. For a scripted development check run `python -m stage3_three.chunk_browser --seed 812033 --seed 812034 --browser /path/to/chromium`. Add `--training-folder NEW_DIRECTORY` on separately assigned training seeds to save frame hashes, singleton rows and aligned suffix labels. The example collector covers the entry fixture. Supply independently reviewed labels on additional training sites before evaluating transfer.

After single-action promotion, run `python -m stage3_three.train_chunks CANDIDATE ADAPTER CONFIRMATION RETENTION SEAL TRAIN_SPLIT LABELS NEW_SUFFIX --device cuda`. The receipt check binds both evaluations to the adapter digest and the confirmation source seal. Run the browser comparison with `--adapter ADAPTER --suffix NEW_SUFFIX` on distinct development seeds. After chunk evaluation selects a suffix, supply `--draft-from NEW_SUFFIX` to the trainer with a new output path to fit the three-token draft. On matched seeds use `--reference-decode` and `--draft DRAFT` for the same target. The speculative path prefills the screenshot and prompt once per suffix decision. Each verification block forks that cache and replays the accepted suffix text before checking the proposal. Rejected drafts cannot contaminate the recurrent state. The reference decoder still recomputes the full prefix for independent parity checks. Measure the cost of cache copies on the target GPU. Published latency measurements must include the frozen first-action prediction, suffix generation and browser observation costs.

The browser report includes each reset hash, first target, exact single write, command history, observation count and elapsed time. A draft-enabled run replays greedy decoding on a third matching reset and checks the suffix token hashes and issued commands. The scripted receipt records two successful paired workflows with zero duplicate-write cases. [Scripted chunk runtime receipt](evidence/executor-chunk-runtime.json)

A CPU architecture check used Transformers 5.24.1, seed 732, a randomly initialized two-layer Qwen3.5 with one linear-attention and one full-attention layer, and a synthetic image patch grid. Native cached greedy generation, full-prefix greedy and three-token speculation returned the same 12 tokens. All draft parameters received finite, nonzero gradients. The untrained draft accepted 0/30 proposals. This check covers multimodal tensor and decoding compatibility only.

The retry-development receipt for singleton 27 verified 26/48 workflows and recorded repeated writes in 18/48. On Observatory seed 1094151, rejection recovery produced eight writes of Oxygen. Include matched rejection and delayed-acknowledgement trajectories when comparing the future chunk policy to its frozen singleton. Report repeated writes by scenario as well as aggregate completion. The source receipt is Canberra’s `structural27-feedback-retry-dev.json`, SHA-256 `fb2d0e9b23f460c6898082c22a3b3bd07f4c295ef2729d1afaa7ef1008b997a0`.
