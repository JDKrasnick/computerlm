"""Build a reproducible receipt for the source split and reviewed label overlay."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .data import BrowserV2, RECEIPT, sha256

ROOT = Path(__file__).parent


def build(browser, labels=None, reviews=None):
    data = {
        "version": "stage3a-manifest-v1",
        "volume": "computerlm-stage2-data",
        "index_paths": {split: f"prepared/browser-v2/{split}.jsonl" for split in ("train", "dev")},
        "source_receipt_sha256": sha256(RECEIPT),
        "index_sha256": {f"{split}.jsonl": browser.receipt["outputs_sha256"][f"{split}.jsonl"]
                        for split in ("train", "dev")},
        "inventory": browser.inventory(),
        "development_suite": "stage3a/development.json",
        "development_sha256": sha256(ROOT / "development.json"),
        "semantic_audit": {"passed": False, "reason": "No reviewed semantic label overlay"},
    }
    if labels is None and reviews is None:
        return data
    if labels is None or reviews is None:
        raise ValueError("Expected both labels and independent reviews")
    episodes = {episode["id"]: (split, episode) for split in ("train", "dev")
                for episode in browser.episodes(split)}
    rows, families = {}, defaultdict(set)
    for line in Path(labels).read_text().splitlines():
        label = json.loads(line)
        episode_id, index = key = label["episode_id"], label["index"]
        split, episode = episodes[episode_id]
        if key in rows or label["split"] != split or not 0 <= index < len(episode["transitions"]):
            raise ValueError(f"Duplicate or misaligned semantic label: {key}")
        if label["source_observation"] != episode["transitions"][index]["before"]:
            raise ValueError(f"Semantic label has the wrong causal prefix: {key}")
        family, repo = label["family"], episode["source"]["repo"]
        families[family].add(repo)
        rows[key] = family, repo
    counts = defaultdict(Counter)
    seen, reviewed_sources = set(), defaultdict(set)
    for line in Path(reviews).read_text().splitlines():
        review = json.loads(line)
        key = review["episode_id"], review["index"]
        if key in seen or not review.get("reviewer"):
            raise ValueError(f"Duplicate or unattributed review: {key}")
        seen.add(key)
        family, repo = rows[key]
        reviewed_sources[family].add(repo)
        totals = counts[family]
        totals["reviewed"] += 1
        totals["intent_correct"] += review["intent_correct"] is True
        totals["outcome_correct"] += review["outcome_correct"] is True
        totals["systematic_issue"] += bool(review.get("systematic_issue"))
    passed = bool(families) and all(
        counts[family]["reviewed"] >= 25 and
        counts[family]["intent_correct"] * 10 >= counts[family]["reviewed"] * 9 and
        counts[family]["outcome_correct"] * 10 >= counts[family]["reviewed"] * 9 and
        not counts[family]["systematic_issue"] and
        reviewed_sources[family] == sources
        for family, sources in families.items()
    )
    data["semantic_audit"] = {
        "passed": passed, "labels_sha256": sha256(labels), "reviews_sha256": sha256(reviews),
        "families": {family: dict(counts[family]) for family in sorted(families)},
    }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume-root", type=Path, required=True)
    parser.add_argument("--index-root", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(BrowserV2(args.volume_root, args.index_root), args.labels, args.reviews),
                     indent=2, sort_keys=True))
