"""Create the owner-approved stratified original-photo split."""
import argparse
import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROLES = ("train", "val", "test")
PERCENT = (70, 15, 15)
FIELDS = ("path", "orig_name", "folder", "species", "specimen_idx",
          "specimen_code", "width", "height", "sha256", "group_id")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def allocate(rows, classes, seed):
    by_class = defaultdict(dict)
    hashes = {}
    paths = set()
    for row in sorted(rows, key=lambda item: item["path"]):
        path, label, digest = row["path"], row["species"], row["sha256"].lower()
        if not path or path in paths or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Duplicate or empty path, or invalid hash: {path}")
        if any(not row[field] for field in FIELDS):
            raise ValueError(f"Incomplete manifest record: {path}")
        if hashes.setdefault(digest, label) != label:
            raise ValueError(f"Exact duplicate has conflicting species labels: {path}")
        paths.add(path)
        by_class[label].setdefault(digest, []).append(row)
    if len(set(classes)) != len(classes) or set(classes) != set(by_class) or not classes:
        raise ValueError("Manifest labels must match the unique canonical species order.")
    assignments = []
    for label in classes:
        buckets = list(by_class[label].values())
        if len(buckets) < 3:
            raise ValueError(f"{label} needs at least three distinct photo hashes.")
        random.Random(f"{seed}:{label}").shuffle(buckets)
        target = [sum(map(len, buckets)) * percent for percent in PERCENT]
        counts = [0, 0, 0]
        # Reserve one shuffled hash bucket per role. Assign the rest by largest
        # deficit against the per-class quota with a seeded tie order.
        tie_order = random.Random(f"{seed}:{label}:ties").sample(range(3), k=3)
        for position, bucket in enumerate(buckets):
            role = tie_order[position] if position < 3 else max(
                tie_order, key=lambda i: target[i] - 100 * counts[i]
            )
            counts[role] += len(bucket)
            assignments.extend({**{field: row[field] for field in FIELDS},
                                "role": ROLES[role]} for row in bucket)
    return sorted(assignments, key=lambda row: row["path"])


def audit(rows, classes):
    counts = {role: Counter() for role in ROLES}
    identifiers = {role: defaultdict(set) for role in ROLES}
    seen_paths = set()
    seen_hashes = {}
    for row in rows:
        role = row["role"]
        path, digest = row["path"], row["sha256"].lower()
        if path in seen_paths or seen_hashes.setdefault(digest, role) != role:
            raise ValueError(f"Repeated source photo or cross-role hash: {path}")
        seen_paths.add(path)
        counts[role][row["species"]] += 1
        for field in ("specimen_code", "group_id"):
            identifiers[role][field].add(row[field])
    if any(set(counts[role]) != set(classes) for role in ROLES):
        raise ValueError("Every role must contain every canonical class.")
    return {
        "evaluation": "held-out-image recognition; same-specimen and same-group photos may cross roles",
        "image_counts": {role: sum(counts[role].values()) for role in ROLES},
        "class_counts": {label: {role: counts[role][label] for role in ROLES}
                         for label in classes},
        "overlap": {
            f"{left}/{right}": {
                field: sorted(identifiers[left][field] & identifiers[right][field])
                for field in ("specimen_code", "group_id")
            } for left, right in itertools.combinations(ROLES, 2)
        },
        "photo_and_exact_hash_disjoint": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--species", type=Path, default=Path("configs/species.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    classes = [row["slug"] for row in sorted(read_csv(args.species), key=lambda row: int(row["id"]))]
    rows = allocate(read_csv(args.manifest), classes, args.seed)
    report = audit(rows, classes)
    report.update(seed=args.seed, target_percent=dict(zip(ROLES, PERCENT)),
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "splits.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*FIELDS, "role"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
