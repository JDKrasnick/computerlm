"""Check a frozen single-action adapter against independent and retention receipts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def indexed(rows, fields, count):
    result = {tuple(row[field] for field in fields): row for row in rows}
    if len(rows) != count or len(result) != count:
        raise ValueError(f"expected {count} distinct cases keyed by {fields}")
    return result


def successes(rows, fields, count, grade):
    cases = indexed(rows, fields, count)
    if any(type(row[grade]) is not bool for row in cases.values()):
        raise ValueError("missing boolean browser grade")
    return sum(row[grade] for row in cases.values())


def confirmed(row):
    actions = row["actions"]
    observations = row["observations"]
    expected = row["expected"]
    acknowledged = actions[-1:] == [["done"]] and observations[-1:] == ["Confirmed: " + expected]
    correct_steps = True
    if "plan" in row:
        plan = row["plan"]
        states = row["states"]
        # The recorder logs state before prediction, observation before dispatch,
        # and action after dispatch. An error may leave one unfinished decision.
        if not (len(actions) <= len(observations) <= len(states)
                <= len(actions) + int(bool(row["error"]))):
            raise ValueError("misaligned scoped decision trace")
        signals = []
        for i, state in enumerate(states):
            active = state["active_index"]
            if (type(active) is not int or not 0 <= active < len(plan)
                    or state["plan"] != plan or state["goal"] != plan[active]
                    or state["bindings"] != {}
                    or state["last_receipt"] != (actions[i - 1] if i else None)):
                raise ValueError("inconsistent scoped decision state")
            if i < len(actions) and active == 0 and actions[i] == ["done"]:
                signals.append(observations[i])
        correct_steps = bool(states and states[-1]["active_index"] == len(plan) - 1
                             and (len(plan) == 1 or signals == ["Selected: " + expected]))
        if row["correct_steps"] is not correct_steps:
            raise ValueError("stored correct_steps inconsistent with scoped trace")
    verified = bool(row["writes"] == [expected] and acknowledged and not row["error"] and correct_steps)
    if row["success"] is not verified:
        raise ValueError("stored completion inconsistent with trace")
    return verified


def assess(name, digest, report, retention, sealed_hash):
    if report["source"] != sealed_hash:
        raise ValueError("confirmation evaluator differs from seal")
    if dict(report["hashes"])[name] != digest or retention["checkpoint"] != digest:
        raise ValueError("checkpoint mismatch between adapter and receipts")
    keys = ("family", "seed", "choice")
    refs = indexed(report["results"]["reference"], keys, 24)
    rows = indexed(report["results"][name], keys, 24)
    if rows.keys() != refs.keys() or not all(confirmed(r) for r in refs.values()):
        raise ValueError("unmatched resets or unsuccessful references")
    families = Counter(family for family, _, _ in refs)
    if sorted(families.values()) != [8, 8, 8]:
        raise ValueError("expected three balanced site families")
    passed = Counter({family: 0 for family in families})
    pairs = Counter()
    duplicates = 0
    for (family, seed, choice), row in rows.items():
        ref = refs[family, seed, choice]
        mate = refs[family, seed, 1 - choice]
        if (("plan" in ref) != ("plan" in row) or row.get("plan") != ref.get("plan")
                or mate["initial"] != ref["initial"] or mate["goal"] == ref["goal"]
                or any(ref[k] != row[k] for k in ("initial", "goal", "expected"))):
            raise ValueError("confirmation reset or instruction mismatch")
        ok = confirmed(row)
        passed[family] += ok
        pairs[family, seed] += ok
        duplicates += len(row["writes"]) > 1
    ordered = successes(retention["ordered"]["cases"], ("mode", "seed"), 48, "verified")
    broad = successes(retention["broad"]["workflows"], ("episode",), 108, "success")
    chains = successes(retention["broad"]["two_goal_workflows"], ("seed",), 12, "verified")
    total = sum(passed.values())
    both = sum(count == 2 for count in pairs.values())
    return dict(checkpoint=digest, verified=total, by_family=passed, pairs=both,
                duplicate_write_cases=duplicates, ordered=ordered, broad=broad, chains=chains,
                ready=(total >= 18 and min(passed.values()) >= 4 and both >= 9 and duplicates == 0
                       and ordered >= 44 and broad >= 104 and chains >= 10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    for field in ("adapter", "confirmation", "retention", "seal"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = assess(args.candidate, sha256(args.adapter.read_bytes()).hexdigest(),
                    json.loads(args.confirmation.read_text()), json.loads(args.retention.read_text()),
                    args.seal.read_text().split()[0])
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ready"] else 1)
