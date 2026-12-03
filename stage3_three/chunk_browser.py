"""Compare policies on matched entry workflows or exercise the runtime with scripted actions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .action_chunks import FRAME, execute


def episode(browser, seed, policy, *, group_reference, training_folder=None):
    from .goal_actions import decision_state, validate
    from .goal_suite import SIZE, setup, teacher_action

    rows, annotations, history = [], [], []
    with browser.new_context(viewport=SIZE) as ctx, TemporaryDirectory() as temp:
        surface, goal, bindings, recipe, verify = setup(ctx, "entry", seed, Path(temp))
        initial = sha256(surface.capture()).hexdigest()
        def predict(frame, state):
            if policy:
                return policy(frame, state)
            index = len(history)
            first = teacher_action(surface, recipe[index])
            suffix = [FRAME]
            # This named fixture has a visible contact field and a supplied text binding.
            if recipe[index:index + 2] == [("click", "#contact"), ("type", "contact")]:
                suffix = [["type", "contact"], FRAME]
            if training_folder:
                digest = sha256(frame).hexdigest()
                name = digest + ".png"
                (training_folder / name).write_bytes(frame)
                row = dict(episode=f"entry-{seed}", frame=name, sha256=digest,
                           state=state, action=first)
                rows.append(row)
                annotations.append(dict(row_sha256=sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(),
                                        suffix=suffix))
            return [first, *(suffix if group_reference else [FRAME])]

        def after(action):
            history.append(action)
            if action[0] not in {"done", "target_absent"}:
                surface.page.evaluate("observeTick()")

        error = None
        try:
            metrics = execute(surface, decision_state(goal, bindings, None), predict, validate,
                              after_action=after)
        except Exception as exc:
            if not policy:
                raise
            error = str(exc)
            metrics = {"history": history}
        success = bool(not error and history[-1:] == [["done"]] and verify([c[0] for c in history]))
        if not policy and not success:
            raise RuntimeError(f"scripted entry verification failed for {seed}")
        writes = surface.page.evaluate("Number(sessionStorage.submits||0)")
        contact = surface.page.locator("#contact").bounding_box()
        first = history[0] if history else []
        hit = False
        if contact and first[:1] == ["click"]:
            x = first[1] * (SIZE["width"] - 1) / 1000
            y = first[2] * (SIZE["height"] - 1) / 1000
            hit = (contact["x"] <= x < contact["x"] + contact["width"]
                   and contact["y"] <= y < contact["y"] + contact["height"])
        saved = surface.page.evaluate("() => [localStorage.contact, localStorage.ref]")
        expected = [bindings["contact"]["value"], f"INV-{1900 + seed}"]
        return dict(seed=seed, initial=initial, success=success, first_target=hit,
                    exact_single_write=(writes == 1 and saved == expected), writes=writes,
                    duplicate_write=writes > 1, error=error, **metrics), rows, annotations


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--suffix", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--reference-decode", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--training-folder", type=Path)
    args = parser.parse_args()
    if bool(args.adapter) != bool(args.suffix) or (args.adapter and args.training_folder):
        parser.error("supply both checkpoints for model evaluation or neither for reference collection")
    if (args.draft or args.reference_decode) and not args.suffix:
        parser.error("decoder comparison requires a suffix checkpoint")
    if len(set(args.seed)) != len(args.seed):
        parser.error("use distinct seeds")
    single = multi = None
    if args.adapter:
        from .train_chunks import load_chunk_policy
        model = load_chunk_policy(args.adapter, args.suffix, args.device, args.local_only,
                                  args.draft, args.reference_decode)
        def single(frame, state):
            return [model.singleton.predict(frame, state), FRAME]
        multi = model.predict
    records, rows, labels = [], [], []
    if args.training_folder:
        args.training_folder.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser)
        for seed in args.seed:
            a, examples, annotations = episode(browser, seed, single, group_reference=False,
                                              training_folder=args.training_folder)
            b, _, _ = episode(browser, seed, multi, group_reference=True)
            if a["initial"] != b["initial"]:
                raise ValueError("unmatched initial screenshots")
            record = dict(single=a, chunk=b)
            if args.draft:
                # Replay on another matched reset. Exclude reference time from draft timing.
                speculative = model.decode_stats[:]
                model.decode_stats.clear()
                draft = model.draft
                model.draft, model.reference_decode = None, True
                greedy, _, _ = episode(browser, seed, multi, group_reference=True)
                model.draft = draft
                reference = model.decode_stats[:]
                model.decode_stats.clear()
                if greedy["initial"] != b["initial"]:
                    raise ValueError("unmatched greedy reset")
                record.update(greedy_chunk=greedy, speculative_steps=speculative,
                              greedy_steps=reference, token_parity=(
                                  [s["tokens_sha256"] for s in reference] ==
                                  [s["tokens_sha256"] for s in speculative]
                                  and greedy["history"] == b["history"]
                                  and not greedy["error"] and not b["error"]))
            records.append(record)
            for row, annotation in zip(examples, annotations, strict=True):
                labels.append(dict(row_index=len(rows), **annotation))
                rows.append(row)
        browser.close()
    if args.training_folder:
        (args.training_folder / "examples.json").write_text(json.dumps(rows))
        (args.training_folder / "chunks.json").write_text(json.dumps(labels))
    joint = [r for r in records if r["single"]["success"] and r["chunk"]["success"]]
    summary = {}
    for arm in ("single", "chunk"):
        summary[arm] = dict(cases=len(records), verified=sum(r[arm]["success"] for r in records),
                            duplicate_cases=sum(r[arm]["duplicate_write"] for r in records),
                            joint_successes=len(joint),
                            mean_observations=(sum(r[arm]["observations"] for r in joint) / len(joint)
                                               if joint else None),
                            mean_seconds=(sum(r[arm]["wall_seconds"] for r in joint) / len(joint)
                                          if joint else None))
    print(json.dumps(dict(scripted=single is None, cases=records, summary=summary,
                          decode_stats=model.decode_stats if args.adapter else []), indent=2))


if __name__ == "__main__":
    main()
