# Implementation and evaluation plan

Public research plan consolidated 10 November 2026. This plan describes intended work and acceptance criteria, not a completed integrated system. See the [research proposal](research-proposal.md) and [architecture](architecture-v1.md).

## ComputerLM v1 stages

Follow these four stages in order. Use the **Verify before moving on** column to decide when a stage is complete. The sections below provide the technical details.

**Current status.** Stage 1 is complete. Stage 2 has prepared the browser dataset and frozen the evaluation protocol. Work is paused at Stage 2.

| Stage | Task | What we need | Verify before moving on |
| --- | --- | --- | --- |
| **1. Check GPU fit · complete** | Test the recurrent Qwen3.8-27B slow path and single-GPU scheduling. | Existing code, a text training sample, one H200, and a synthetic fast controller. | The 27B text core trained and resumed bit-for-bit on one H200. A GPU trace confirmed simultaneous execution with the synthetic controller using CUDA green contexts. |
| **2. Prepare data and freeze evaluation · $175** | Prepare public browser demonstrations, freeze the held-out evaluation, and record the published stock Qwen3.8-27B result. | WebChain v2 and MolmoWeb demonstrations, WebSTAR recovery candidates, and WebArena-Verified tasks and graders. | A versioned dataset has aligned screenshots, actions, and next observations. The held-out tasks, graders, and run settings are pinned before training. The matched stock baseline runs in Stage 4. |
| **3. Adapt and integrate ComputerLM · $475** | Adapt pretrained Qwen3.8-27B for recurrent reasoning and learned guidance. Compare a capable fast controller with an on-demand medium planner paired with a substantially smaller fast controller in the [integration pilot](#stage-3-integration-pilot). | The Stage 2 training data, pretrained weights for the selected models, and one H200. | An integrated checkpoint reloads and runs on one GPU. Controlled examples show that changing guidance changes actions as expected, and a GPU trace shows actual overlap on browser workflows. Report verified success, end-to-end latency, and compute cost for both pilot arms. |
| **4. Measure the result · $175** | Compare ComputerLM with stock 27B on the same held-out tasks, hardware, observations, and action limits. | Both checkpoints, the fixed test suite, and per-task timing and cost logs. | Verify task success with the graders. The v1 target is to match or improve success, finish faster, and cost less per verified success. Count failures and retries in cost. The working targets are 25% lower median completion time on tasks both solve and 25% lower compute cost per verified success across all attempts. |

The $1,000 Modal grant budgeted $75 for Stage 1 and keeps $100 in reserve for reruns and storage. Consider asking for more credits after Stage 3 if development results indicate a path to the success, speed, and cost targets.

## Stage 2 data and evaluation plan

1. **Prepare the public training set.** Use complete WebChain v2 Trace SFT episodes and MolmoWeb synthetic demonstrations for routine browser skills. Use WebSTAR to find observed mistakes and recovery sequences. Treat its step scores as annotations and check the recorded action and resulting screen before using a recovery candidate as supervision. Consider the AgentNet browser subset if it fills a coverage gap. [WebChain v2](https://huggingface.co/datasets/webagentlab/webchain), [MolmoWeb](https://github.com/allenai/molmoweb#training), [WebSTAR](https://huggingface.co/datasets/microsoft/WebSTAR), [AgentNet](https://huggingface.co/datasets/xlangai/AgentNet)
2. **Audit and version the data.** Verify screenshot → action → next observation alignment on a sample. Preserve full episodes, source revisions, licenses, and observed outcomes or timing where available. Split by episode and task family before making training windows, and exclude overlap with the held-out evaluation.
3. **Prepare data for the fast controller and guidance interface.** Use public traces to train the fast controller on routine browser actions. Train the integrated system on waits, recovery, memory across observations, and stale guidance while keeping ordinary browser traces in the mix. For any custom handoff data, record the slow path's source observation and publication event, the fast path's observation when it receives the guidance, intervening actions and receipts, and the next action or wait. Check outcomes in the app. Pair cases where the same guidance arrives before and after a relevant change, and include unrelated changes where the guidance still applies. Reuse public traces when the events support the label. Collect fresh, instrumented episodes during Stage 3 if recurring development failures need them.
4. **Freeze evaluation and record the external reference.** Pin the WebArena-Verified task IDs, grader revision, environments, model-visible observations, and action and time limits. Qwen reports 64.8% for stock Qwen3.8-27B with the official grader under the OSWorld scaffold. In Stage 4, run stock Qwen and ComputerLM under matched conditions and measure verified success, end-to-end time, and billed compute cost per verified success, including failures and retries. [WebArena-Verified](https://github.com/ServiceNow/webarena-verified), [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-27B#vl-performance)

**Prepared dataset.** `prepared/browser-v2` in the `computerlm-stage2-data` Modal Volume indexes 7,931 training episodes and 73,858 recorded transitions, plus 1,666 development episodes and 20,913 transitions. The splits have disjoint task domains, with shared search navigation allowed, and all three demonstration sources are represented in both splits. The index references the pinned screenshot shards and keeps the original action formats. The build filtered known benchmark hosts and exact or near-matching benchmark instructions. It separately indexes 6,440 executed action-outcome candidates and 592 WebSTAR recovery candidates. The cloud readback verified all output checksums and the build decoded sampled before-and-after images across each source and split.

**Easy and medium browser coverage.** Prioritize pixel grounding, navigation and retrieval, exact form entry, settings and record edits, small cross-page or cross-tab transfers, and verification and recovery after one action fails or remains pending. Easy tasks have an explicit target and value. Medium tasks combine a few dependent operations or require one bounded recovery. Rank coverage by distinct task and layout families, and use independently checked outcomes for workflows that change application state. The current training index has 69 tab-focus actions and one new-tab action. MolmoWeb stores element IDs in the index, and its source bounding boxes give in-viewport centers for 29,288 of 30,264 indexed clicks. Convert the usable labels to screen coordinates before pixel-only training and review the remaining labels. [MolmoWeb action formatter](https://github.com/allenai/molmoweb/blob/bab3fc3f1bff5b42c0624c073b68ddf9ad651d91/train/olmo/data/web_datasets.py#L1039-L1066)

**Frozen evaluation.** `computerlm-webarena-verified-v1` selects 40 distinct task templates across GitLab, Reddit, shopping, and shopping administration, including four cross-site tasks. The protocol uses screenshots, the task instruction, and the last eight actions and their visible execution statuses. Both models get the same 50-action and five-minute limits. The four environment images and v1.2.3 grader are pinned, and the grader passed the official demo replay. Stage 4 runs the live matched comparison.

## Current implementation boundary

Ongoing development includes a task/measurement harness and a cache-free wrapper around native Qwen text modules. One-pass execution bypasses feedback; additional latent steps feed continuous state through the same middle blocks. Tiny-model software checks and a small pretrained diagnostic test exercise numerical plumbing. They do not demonstrate persistent semantic task memory, continuous event ingestion, multimodal 27B quality, learned handoffs, fast-path execution, or architectural speed/cost gains.

The initial slow-path experiment selects Qwen3.8-27B for adaptation. Exact layer partition, adapter scope, memory capacity, losses, curriculum mixture, gradient windows, hardware and training budget remain profiling and development decisions. This public documentation update does not publish unfinished code, evaluation artifacts or model weights.

## 1. Freeze task and measurement contracts

Define easy/medium workflow families before evaluating: forms, settings, file operations and bounded application workflows. Use resettable environments, declared screenshot/UI-text access, structured actions, execution receipts and independent exact outcome checks. Reserve held-out episodes and task/template families before generating training prefixes.

Record capture/encoding, prefill, reasoning, action selection, connector execution, UI waits, slow updates, retrieval, synchronization and recovery. Distinguish model errors from service failures. Keep actor timing separate from grading and setup.

The development real-browser track uses upstream Gitea in a disposable container and pinned Playwright Chromium. Synthetic diagnostics and structured-snapshot slow-guidance tasks are separately labelled. One app is not general computer-use coverage; structured guidance success is not application success or evidence of latent mechanisms.

## 2. Adapt and profile the slow core

Retain pretrained encoder and decoder/readout around shared recurrent middle blocks. Begin with one-pass parity, stable gradients and cache-free execution before optimizing cache reuse or kernels. Preserve native vision processing while separately validating multimodal integration. Latent-depth recurrence must not be mistaken for memory across observations.

Start with frozen pretrained Qwen weights and train the recurrent feedback, memory, and guidance interfaces. Evaluate whether the guidance improves the fast controller's decisions on development tasks. If those checks point to a limitation in the slow core, test targeted adapters and compare with the frozen and nonrecurrent controls. Profile device memory, time to useful guidance, and total compute.

## 3. Install persistent state and event interfaces

Keep learned task, observed-state, reasoning-memory and guidance interfaces alongside explicit goals, constraints, exact values, evidence references and ordered receipts. Bound recent context, retain original instructions and provide retrieval from older episode evidence.

Consume events at defined completed latent boundaries. Distinguish confirmed facts, pending action effects and predictions. When evidence invalidates a guidance packet, withdraw the whole packet and publish a coherent replacement. Unrelated observations or age alone need not invalidate compatible guidance. Preserve state across pause/resume and reset it between unrelated tasks.

## 4. Collect and audit sequential data

Record task, observation, action, next observation, outcome and timing. Include failed actions, delays, recovery, interruptions and instruction changes. Supervise predictions from observed transitions; an imagined alternative outcome is not an executed branch.

Candidate public trajectories require revision, license, alignment, provenance and split audits. Keep held-out outputs and corrections out of training. Use ChatGPT through the signed-in Codex CLI for the selected teacher pipeline. Teacher targets are compact public outputs based only on available episode prefixes, not hidden activations or private reasoning. Review labels before training; teacher context and student context conditions must be disclosed.

## 5. Train through a staged curriculum

1. Stabilize latent recurrence while retaining pretrained language and reasoning ability.
2. Learn short computer-use guidance, simple memory carry and publication/completion readouts.
3. Train persistent memory and harder reasoning together on delayed dependencies, constraints and recovery.
4. Add longer changing workflows, event-boundary updates, prediction correction, guidance replacement and interruption.
5. Refine using independently verified interaction outcomes and supervised corrections. Preference training or RL can be evaluated later.

Install memory interfaces before the curriculum. Retain earlier skills in later mixtures. Train memory writes through their effects on later decisions, with bounded unrolls and gradient windows. Depth recurrence and cross-event memory need distinct gradient paths. Initial structured readouts provide supervision, but only a receiving fast module can establish the usefulness of a learned compact handoff.

Post-training is part of the proposal, not an alternative to architecture work. It can reduce mistakes, excess actions and generated reasoning. The experiment asks whether persistent learned state and independently executing paths provide additional gains.

## 6. Add fast execution and prediction

Build a lightweight observation/state updater, grounded action head, candidate transition predictions and a wait gate. A pretrained 4B-class vision-language model is a candidate for the two-path fast controller. Supervise grounded actions and predictions from recorded browser transitions, then train the controller to use slow-path guidance.

The fast path must execute routine actions without a full slow-model pass. The slow path continues during active tasks, including executor waits, and publishes compatible guidance adaptively. Protect action-path compute and bandwidth. Test delayed guidance, failed clicks, duplicate events, loading screens, unexpected dialogs and incorrect predictions.

### Stage 3 integration pilot

The [staged training plan for both designs](stage-3-training-plan.md) specifies the checkpoint choices, latent and explicit handoff interfaces, training targets, launch gates, and development selection rule.

Run one architecture comparison to test whether delegating local UI planning to an on-demand medium path lets a substantially smaller fast controller finish tasks faster and at lower compute cost per verified success.

| Design | Responsibilities and training targets |
| --- | --- |
| **Two paths** | The slow path sets the subgoal, such as making a specific repo private. Train the fast controller to infer the UI procedure from the subgoal and live observation, select and ground actions, and handle routine recovery. |
| **Three paths** | The slow path sets the same subgoal. Train the medium planner to turn it into a short sequence of conditional UI steps, such as opening Settings, finding the visibility control, and checking the confirmation dialog. Train a substantially smaller fast controller to ground each step in the live UI, act, check the observed result, and signal when it needs to wait or replan. The medium planner handles local replanning. |

Reuse the same browser trajectories where possible. For the three-path arm, annotate step-level intents, observable conditions, and expected transitions so the medium planner learns what to hand off and the smaller controller learns to execute it. Use only information available at the time of the handoff to construct planner inputs. Controller capacity and supervision differ by design. This comparison measures the effect of the full architecture change, including the smaller controller.

Have the medium planner run on demand and prepare likely next steps while the browser loads or the fast controller executes earlier steps. The fast controller checks each step against the current UI before acting. The slow path continues reasoning and can revise the goal as new evidence arrives. Record when guidance is published, adopted, or invalidated, and trace GPU execution to verify which computations overlap.

Use the same slow backbone, development tasks, observations, hardware, limits, and independent outcome checks. Include routine settings workflows and cases where a layout or confirmation dialog differs from the expected one. Compare verified success, end-to-end latency, and compute cost per verified success, including all planner calls, failures, and retries. Record how often and how long the fast controller waits for medium-path guidance. Report model sizes and training effort for each arm so the inference savings can be weighed against the added training work.

## 7. Test speed, computation and reliability together

Compare a sequential VLM, optimized small specialized VLMs, external-state systems, an asynchronous fast/slow baseline without prediction, and the full proposal. Add matched ablations for learned memory, state reset/shuffling, latent depth, prediction and guidance reuse. Disclose any differences in backbone, training, tools, context, serving hardware or budgets.

Report independent exact completion, partial scores separately, success versus elapsed time, mean/median/tail completion and action latency, model calls, actions/retries, waits, memory use, retrieval and measured or explicitly estimated compute. Count the complete task cost of both paths, prediction, state maintenance, serving and recovery. Token counts alone do not measure latent-loop FLOPs, and API prices do not establish architectural efficiency.

Evaluate latency at comparable success and on the same jointly solved tasks, while retaining overall success and all failed attempts in the report. Do not select only successful or easy-for-this-model runs to claim superiority. Report fixed-time-budget success alongside generous-budget success and uncertainty across repeated runs.

## Evaluation integrity

Qualitative grading uses ChatGPT through the signed-in Codex CLI after the actor episode. A judge error is a batch hard stop; do not retry, substitute providers, invent scores or grade subsequent episodes without explicit direction. Judge time and qualitative rubrics remain separate from actor timing and deterministic outcomes. Missing evidence is unassessed, not a fabricated score.

Shared grading assesses observable alignment, state tracking and evidence use. Do not infer private reasoning, prediction or learned handoffs from fluent prose. Instrumented decision summaries are a separate condition, and prefix evaluations must exclude future observations and outcomes. Favorable judgments cannot override failed task invariants.

## Deliverable and success gates

The eventual deliverable is weights/configuration, a runtime supporting resident state and asynchronous latent updates, and a computer connector. Serving-engine support for the unmodified base model does not establish support for the proposed recurrence or scheduler.

First establish stable recurrent adaptation and useful memory on controlled development tasks. Then establish one complete bounded application workflow with independent outcomes and logs showing real fast-path independence, continuous slow computation, observation correction and stale-guidance handling. Only controlled broader comparisons can establish lower completion time, compute or cost at comparable success. Novelty requires a separate prior-art assessment.
