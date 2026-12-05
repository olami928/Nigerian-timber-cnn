"""Plan a provisional Protocol A split from a frozen photo manifest."""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ROLES = ("train", "val", "test")


def load_rows(manifest, species):
    with species.open(newline="", encoding="utf-8") as stream:
        classes = [row["slug"] for row in csv.DictReader(stream)]
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Canonical species slugs must be nonempty and unique.")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if set(classes) != {row["species"] for row in rows}:
        raise ValueError("Manifest species must match the canonical class list.")
    paths = set()
    for row in rows:
        path = row["path"]
        row["sha256"] = row["sha256"].lower()
        if not path or path in paths or not row["group_id"] or not row["specimen_code"]:
            raise ValueError("Photo paths must be unique and group and specimen IDs are required.")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid SHA-256 for {path}")
        paths.add(path)
    return sorted(rows, key=lambda row: row["path"]), classes


def photo_components(rows):
    """Take the transitive closure of shared group IDs and exact hashes."""
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for column in ("group_id", "sha256"):
        first = {}
        for index, row in enumerate(rows):
            other = first.setdefault(row[column], index)
            left, right = root(index), root(other)
            parent[max(left, right)] = min(left, right)

    components = defaultdict(list)
    for index, row in enumerate(rows):
        components[root(index)].append(row)
    by_class = defaultdict(list)
    for component in components.values():
        labels = {row["species"] for row in component}
        if len(labels) != 1:
            paths = ", ".join(row["path"] for row in component)
            raise ValueError(f"An indivisible component has conflicting labels: {paths}")
        by_class[component[0]["species"]].append(component)
    return by_class


def select_holdout(available, target_images, reserve):
    """Greedily approach the target while reserving components for other roles."""
    selected = []
    count = 0
    while len(available) > reserve:
        index = min(range(len(available)),
                    key=lambda i: abs(target_images - count - len(available[i])))
        size = len(available[index])
        if selected and abs(target_images - count - size) >= abs(target_images - count):
            break
        selected.append(available.pop(index))
        count += size
    return selected


def plan(rows, classes, seed, val_fraction=0.15, test_fraction=0.15):
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1
            and val_fraction + test_fraction < 1):
        raise ValueError("Holdout fractions must be positive and sum to less than one.")
    groups = photo_components(rows)
    assignments = []
    for label in classes:
        available = list(groups[label])
        random.Random(f"{seed}:{label}").shuffle(available)
        total = sum(map(len, available))
        # With two components, prioritize train and test coverage. With one,
        # retain the class for training and report its absence from both holdouts.
        test = select_holdout(available, total * test_fraction,
                              2 if len(available) >= 3 else 1)
        val = select_holdout(available, total * val_fraction, 1) if len(available) > 1 else []
        for role, components in zip(ROLES, (available, val, test)):
            for component in components:
                key = component[0]["path"]
                for row in component:
                    assignments.append({**row, "component_id": key, "role": role})
    return sorted(assignments, key=lambda row: row["path"])


def audit(assignments, classes):
    counts = {role: Counter() for role in ROLES}
    role_by_id = {key: {} for key in ("path", "group_id", "sha256", "component_id")}
    for row in assignments:
        role = row["role"]
        counts[role][row["species"]] += 1
        for key, values in role_by_id.items():
            previous = values.setdefault(row[key], role)
            if previous != role:
                raise ValueError(f"{key} crosses roles: {row[key]}")
    specimens = {role: {row["specimen_code"] for row in assignments if row["role"] == role}
                 for role in ROLES}
    return {
        "images_by_role": {role: sum(counts[role].values()) for role in ROLES},
        "class_counts": {role: {label: counts[role][label] for label in classes} for role in ROLES},
        "absent_classes": {role: [label for label in classes if not counts[role][label]]
                           for role in ROLES},
        "specimens_shared_with_training": {
            role: len(specimens["train"] & specimens[role]) for role in ("val", "test")
        },
        "photo_group_and_exact_hash_audit": "passed",
        "cross_group_near_duplicate_audit": "pending",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--species", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    rows, classes = load_rows(args.manifest, args.species)
    assignments = plan(rows, classes, args.seed)
    report = audit(assignments, classes)
    report.update(protocol="A", status="provisional", seed=args.seed,
                  val_fraction_target=0.15, test_fraction_target=0.15,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  class_order=classes)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "assignments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(assignments[0]))
        writer.writeheader()
        writer.writerows(assignments)
    with (args.output_dir / "audit.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
