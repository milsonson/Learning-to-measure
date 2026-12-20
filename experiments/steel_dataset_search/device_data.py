"""Join fixed panel clips to original recordings and acquisition devices."""

import csv
from hashlib import file_digest, sha256
from pathlib import Path


def recording_id(row):
    take = row.get("recording", row["sample_id"].rsplit("_e", 1)[0]).rsplit("_", 1)[-1]
    return f"{row['sample_id'][:4]}_{row['shape']}_{row['label']}_{int(take)}"


def source_inventory(table, steel_root, clips):
    wanted = {recording_id(clip) for clip in clips}
    inventory = {}
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["recording_id"]
            if key not in wanted:
                continue
            if key in inventory:
                raise ValueError(f"Multiple inventory entries for {key}")
            path = steel_root / row["source_dir"] / Path(row["source_path"]).name
            if row["device"] not in ("A", "B") or not path.is_file():
                raise ValueError(f"Missing device or original source for {key}: {path}")
            inventory[key] = {**row, "path": path}
    missing = wanted - inventory.keys()
    if missing:
        raise ValueError(f"Missing source recording mappings: {sorted(missing)}")
    return inventory


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory_fingerprint(table):
    return sha256(table.read_bytes()).hexdigest()
