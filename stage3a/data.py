"""Read-only access to the verified Stage 2 browser-v2 index and shards."""
from collections import Counter
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

RECEIPT = Path(__file__).with_name("browser-v2-receipt.json")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class BrowserV2:
    def __init__(self, volume_root, index_root=None, *, receipt=RECEIPT):
        self.root = Path(volume_root)
        self.index = Path(index_root) if index_root else self.root / "prepared/browser-v2"
        self.receipt = json.loads(Path(receipt).read_text())
        self.shards = {(item["repo"], item["path"]): item for item in self.receipt["source_files"]}

    def episodes(self, split):
        if split not in ("train", "dev"):
            raise ValueError("Expected browser-v2 train or dev")
        path = self.index / f"{split}.jsonl"
        if sha256(path) != self.receipt["outputs_sha256"][path.name]:
            raise ValueError(f"Index checksum mismatch: {path}")
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)

    @lru_cache(maxsize=16)
    def _shard(self, repo, file):
        import pyarrow.parquet as pq

        item = self.shards[repo, file]
        path = self.root / "raw" / repo / file
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Shard checksum mismatch: {path}")
        return pq.ParquetFile(path)

    def raw_row(self, episode, columns):
        source = episode["source"]
        shard = self._shard(source["repo"], source["file"])
        table = shard.read_row_group(source["group"], columns=list(columns))
        index = source["row"]
        return {name: table[name][index].as_py() for name in columns}

    @staticmethod
    def image(episode, raw, frame_id):
        from PIL import Image

        images = raw["images"]
        entry = (images[frame_id] if isinstance(frame_id, int) else
                 next(item for item in images if Path(item["path"]).name == frame_id))
        encoded = entry["bytes"] if isinstance(entry, dict) else entry
        frame = next(frame for frame in episode["frames"] if frame["id"] == frame_id)
        with Image.open(io.BytesIO(encoded)) as image:
            expected = frame["width"], frame["height"]
            if all(value is not None for value in expected) and image.size != expected:
                raise ValueError(f"Screenshot dimensions differ from index for {episode['id']}/{frame_id}")
            return image.convert("RGB")

    def inventory(self):
        domains, ids, counts = {}, {}, {}
        for split in ("train", "dev"):
            domains[split], ids[split] = set(), set()
            counts[split] = Counter()
            for episode in self.episodes(split):
                if episode["id"] in ids[split]:
                    raise ValueError("Duplicate episode")
                ids[split].add(episode["id"])
                domains[split].update(episode["split_domains"])
                frames = episode["frames"]
                observed = [(step["before"], step["after"]) for step in episode["transitions"]]
                expected = [(a["id"], b["id"]) for a, b in zip(frames, frames[1:])]
                if observed != expected:
                    raise ValueError(f"Broken observation chain: {episode['id']}")
                counts[split]["transitions"] += len(observed)
                counts[split][episode["source"]["repo"]] += 1
        if ids["train"] & ids["dev"] or domains["train"] & domains["dev"]:
            raise ValueError("Train and dev overlap")
        return {
            split: {"episodes": len(ids[split]), "domains": len(domains[split]), **counts[split]}
            for split in ("train", "dev")
        }


def molmo_point(episode, index, raw):
    """Ground a single aligned Molmo click. Missing/ambiguous targets stay masked."""
    import re

    step = episode["transitions"][index]
    if not re.match(r"\s*(click|dblclick)\(", step["action"]):
        return None
    turns = raw["trajectory"]
    turns = json.loads(turns) if isinstance(turns, str) else turns
    turn = turns[sorted(turns, key=int)[index]]
    action = turn["action"]
    if action["action_str"] != step["action"]:
        raise ValueError("Raw action differs from index")
    output = action.get("action_output") or {}
    output = json.loads(output) if isinstance(output, str) else output
    params = output.get("action") or {}
    try:
        if "bbox" in params:
            x, y, width, height = map(float, params["bbox"])
            if width <= 0 or height <= 0:
                return None
            x, y = x + width / 2, y + height / 2
        else:
            x, y = float(params["x"]), float(params["y"])
        width, height = turn["image_w"], turn["image_h"]
        if 0 <= x < width and 0 <= y < height:
            return x / width, y / height
    except (KeyError, ValueError, TypeError):
        return None
    return None
