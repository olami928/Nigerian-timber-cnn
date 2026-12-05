"""Read-only preflight for the original timber photographs."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image

# These aliases map GitHub specimen folders to their current Drive names.
DRIVE_ALIASES = {"arere": "arere1", "teak": "teak1"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def validate(manifest_path, dataset_root):
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The manifest has no image records.")
    if not dataset_root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset_root}")

    expected = set()
    issues = []
    opened = 0
    valid = 0
    for row in rows:
        folder, name = row["folder"], row["orig_name"]
        if any(not value or value in {".", ".."} or "/" in value or chr(92) in value
               for value in (folder, name)):
            raise ValueError("Manifest folder and filename must be single path components.")
        direct = dataset_root / folder
        alias = dataset_root / DRIVE_ALIASES.get(folder, folder)
        # Prefer an exact name, but reject ambiguous roots with both variants.
        if direct != alias and direct.is_dir() and alias.is_dir():
            raise ValueError(f"Both folder variants exist for {folder}.")
        actual_folder = direct if direct.is_dir() else alias
        relative_path = actual_folder.relative_to(dataset_root) / name
        expected.add(relative_path)
        try:
            payload = (dataset_root / relative_path).read_bytes()
        except OSError as error:
            issues.append({"path": str(relative_path), "problem": type(error).__name__})
            continue

        problems = []
        if hashlib.sha256(payload).hexdigest() != row["sha256"].lower():
            problems.append("sha256_mismatch")
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                opened += 1
                if image.size != (int(row["width"]), int(row["height"])):
                    problems.append("dimension_mismatch")
        except (OSError, ValueError, Image.DecompressionBombError):
            problems.append("unreadable_image")
        for problem in problems:
            issues.append({"path": str(relative_path), "problem": problem})
        valid += not problems

    found = {path.relative_to(dataset_root) for path in dataset_root.glob("*/*")
             if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
    hash_counts = Counter(row["sha256"].lower() for row in rows)
    return {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest_images": len(rows),
        "manifest_duplicate_hashes": sorted(h for h, count in hash_counts.items() if count > 1),
        "images_opened": opened,
        "images_matching_manifest": valid,
        "issues": issues,
        "unlisted_images": sorted(map(str, found - expected)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = validate(args.manifest, args.dataset_root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Opened {report['images_opened']} of {report['manifest_images']} listed images.")
    print(f"Recorded {len(report['issues'])} issues and {len(report['unlisted_images'])} unlisted images.")
    if report["issues"] or report["manifest_duplicate_hashes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
