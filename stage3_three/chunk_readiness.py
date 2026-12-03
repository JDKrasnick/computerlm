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
    return (row["writes"] == [row["expected"]] and row["actions"][-1:] == [["done"]]
            and row["observations"][-1:] == ["Confirmed: " + row["expected"]]
            and not row["error"])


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
        if (mate["initial"] != ref["initial"] or mate["goal"] == ref["goal"]
                or any(ref[k] != row[k] for k in ("initial", "goal", "expected"))):
            raise ValueError("confirmation reset or instruction mismatch")
        ok = confirmed(row)
        if ok != row["success"]:
            raise ValueError("stored completion inconsistent with trace")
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
