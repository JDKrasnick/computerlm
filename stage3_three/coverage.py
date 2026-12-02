"""Inventory browser-v2 actions and sample review candidates for the first three-path pilot."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from stage3a.data import BrowserV2


ACTION_NAMES = {"keyboard_type": "type", "keyboard_press": "press",
                "press_enter": "press", "double_click": "dblclick", "goto": "navigate"}
PILOT_ACTIONS = ("click", "type")


def action_kind(action):
    if isinstance(action, str):
        name = action.partition("(")[0].strip()
    elif isinstance(action, list) and len(action) == 1:
        name = action[0]["action"]
    else:
        return "unclassified"
    return ACTION_NAMES.get(name, name)


def build(browser, per_source):
    inventory = browser.inventory()
    counts = defaultdict(Counter)
    candidates = defaultdict(list)
    for split in inventory:
        for episode in browser.episodes(split):
            repo = episode["source"]["repo"]
            for index, transition in enumerate(episode["transitions"]):
                kind = action_kind(transition["action"])
                counts[split, repo][kind] += 1
                if kind in PILOT_ACTIONS:
                    key = f"{episode['id']}:{index}"
                    rank = sha256(key.encode()).hexdigest()
                    candidates[split, repo, kind].append((rank, episode["id"], index, transition))

    coverage, batch = {}, []
    for (split, repo), actions in sorted(counts.items()):
        coverage.setdefault(split, {})[repo] = dict(sorted(actions.items()))
        for kind in PILOT_ACTIONS:
            seen = set()
            for _, episode_id, index, transition in sorted(candidates[split, repo, kind]):
                if episode_id in seen:
                    continue
                seen.add(episode_id)
                batch.append({"split": split, "repo": repo, "action_kind": kind,
                              "episode_id": episode_id, "index": index,
                              "source_observation": transition["before"],
                              "next_observation": transition["after"]})
                if len(seen) == per_source:
                    break
    return {"inventory": inventory, "actions_by_source": coverage,
            "index_sha256": {f"{split}.jsonl": browser.receipt["outputs_sha256"][f"{split}.jsonl"]
                             for split in inventory},
            "requested_per_split_source_action": per_source,
            "review_candidates": batch}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=9)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("--per-source must be positive")
    print(json.dumps(build(BrowserV2(args.index_root, args.index_root), args.per_source), indent=2))
