"""CPU-only, frozen-feature baseline for the approved 29-class photo split.

This is a separate exploratory experiment, NOT an update to historical
ShuffleNetV2/ResNet18 checkpoints or the Android application's ONNX model.
No CUDA or Colab GPU is needed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

VARIANTS = {"A": (6, 8, 112), "B": (6, 8, 224),
            "C": (3, 4, 112), "D": (3, 4, 224)}
ARCHITECTURES = ("resnet18", "shufflenet_v2")
ROLES = ("train", "val", "test")
WEIGHTS = {
    "resnet18": "ResNet18_Weights.IMAGENET1K_V1",
    "shufflenet_v2": "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_split(rows: list[dict[str, str]], classes: list[str]) -> dict:
    """Fail for missing classes, crossed hashes, duplicate paths or invalid roles."""
    if not rows or len(classes) != len(set(classes)):
        raise ValueError("Nonempty split and unique canonical classes required.")
    counts = {role: Counter() for role in ROLES}
    seen_paths = set()
    hash_roles = {}
    overlaps = {role: defaultdict(set) for role in ROLES}
    for row in rows:
        role = row.get("role")
        label = row.get("species")
        path = row.get("path")
        digest = row.get("sha256", "").lower()
        if role not in ROLES or label not in classes:
            raise ValueError("Unknown role or species in split.")
        if not path or path in seen_paths:
            raise ValueError(f"Duplicate or missing source photo path: {path}")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 for {path}")
        if digest in hash_roles and hash_roles[digest] != role:
            raise ValueError(f"Exact image hash crosses partitions: {path}")
        seen_paths.add(path)
        hash_roles[digest] = role
        counts[role][label] += 1
        for name in ("specimen_code", "group_id"):
            if row.get(name):
                overlaps[role][name].add(row[name])
    for role in ROLES:
        if set(counts[role]) != set(classes):
            raise ValueError(f"Missing species in {role}: {sorted(set(classes)-set(counts[role]))}")
    return {
        "evaluation": "held-out-image recognition; specimens/groups may overlap",
        "image_counts": {role: sum(counts[role].values()) for role in ROLES},
        "class_counts": {name: {role: counts[role][name] for role in ROLES}
                         for name in classes},
        "train_test_shared_specimens":
            len(overlaps["train"]["specimen_code"] & overlaps["test"]["specimen_code"]),
        "train_test_shared_groups":
            len(overlaps["train"]["group_id"] & overlaps["test"]["group_id"]),
        "source_paths_and_hashes_disjoint": True,
    }


def resolve_photo(row: dict, dataset_root: Path) -> Path:
    """Resolve the real specimen directory; labels stay combined in the CSV."""
    from src.validate_images import DRIVE_ALIASES
    folder, name = row["folder"], row["orig_name"]
    for item in (folder, name):
        if not item or item in {".", ".."} or "/" in item or "\\" in item:
            raise ValueError("Unsafe manifest path component.")
    original = dataset_root / folder / name
    alias = dataset_root / DRIVE_ALIASES.get(folder, folder) / name
    if original.is_file():
        return original
    if alias.is_file():
        return alias
    raise FileNotFoundError(f"Photo missing: {original} (alias {alias})")


def make_encoder(architecture: str, input_size: int, preprocessing: str, threads: int):
    """Return a frozen ImageNet encoder and per-patch transform, always on CPU."""
    import torch
    from PIL import Image, ImageOps
    from torchvision import models, transforms

    torch.set_num_threads(threads)
    if architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif architecture == "shufflenet_v2":
        model = models.shufflenet_v2_x1_0(
            weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    model.fc = torch.nn.Identity()
    model.eval().to(torch.device("cpu"))
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if preprocessing == "pad":
        geometry = transforms.Lambda(
            lambda image: ImageOps.pad(image, (input_size, input_size),
                                       method=Image.Resampling.BILINEAR,
                                       color=(0, 0, 0)))
    elif preprocessing == "stretch":
        geometry = transforms.Resize((input_size, input_size))
    else:
        raise ValueError("preprocessing must be pad or stretch")
    transform = transforms.Compose([
        geometry,
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return model, transform


def patch_views(image, rows: int, cols: int):
    """Partition original pixels once; handle dimensions not divisible by 3x4."""
    width, height = image.size
    if width < cols or height < rows:
        raise ValueError("Image too small for patch grid.")
    for r in range(rows):
        for c in range(cols):
            left = c * width // cols
            upper = r * height // rows
            right = (c + 1) * width // cols
            lower = (r + 1) * height // rows
            yield image.crop((left, upper, right, lower))


def feature_for_photo(row: dict, root: Path, cache: Path,
                      model, transform, variant: str, arch: str,
                      preprocessing: str, batch_size: int):
    """Compute once and persist a per-image mean feature vector for resumption."""
    import numpy as np
    import torch
    from PIL import Image
    from itertools import islice

    fingerprint = hashlib.sha256(
        f"{row['path']}|{row['sha256']}|{arch}|{variant}|{preprocessing}|v1"
        .encode("utf-8")).hexdigest()
    target = cache / f"{fingerprint}.npy"
    if target.is_file():
        array = np.load(target, allow_pickle=False)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError(f"Damaged feature cache: {target}")
        return array

    grid_rows, grid_cols, _ = VARIANTS[variant]
    with Image.open(resolve_photo(row, root)) as source:
        image = source.convert("RGB")
        views = patch_views(image, grid_rows, grid_cols)
        totals = None
        count = 0
        with torch.inference_mode():
            while True:
                patches = list(islice(views, batch_size))
                if not patches:
                    break
                batch = torch.stack([transform(patch) for patch in patches])
                features = model(batch).cpu().numpy().astype(np.float64)
                summed = features.sum(axis=0)
                totals = summed if totals is None else totals + summed
                count += len(patches)
    if count != grid_rows * grid_cols:
        raise RuntimeError("Patch count does not match configured grid.")
    result = (totals / count).astype(np.float32)
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, result, allow_pickle=False)
    os.replace(temporary, target)
    return result


def save_json(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_predictions(path: Path, source_rows, predictions, classes):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "true_species", "prediction"])
        writer.writeheader()
        for row, prediction in zip(source_rows, predictions):
            writer.writerow({"path": row["path"], "true_species": row["species"],
                             "prediction": classes[int(prediction)]})


def score(rows, predictions, classes):
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score, matthews_corrcoef)
    labels = [r["species"] for r in rows]
    guess = [classes[int(p)] for p in predictions]
    return {
        "accuracy": float(accuracy_score(labels, guess)),
        "macro_f1": float(f1_score(labels, guess, labels=classes,
                                   average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, guess)),
        "per_class": classification_report(
            labels, guess, labels=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, guess, labels=classes).tolist(),
    }


def run(args):
    split = read_csv(args.split)
    species = read_csv(args.species)
    classes = [r["slug"] for r in sorted(species, key=lambda x: int(x["id"]))]
    report = check_split(split, classes)
    if args.audit_only:
        print(json.dumps(report, indent=2))
        return

    import importlib.metadata
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.validate_images import validate

    if args.dataset_root is None or args.run_dir is None:
        raise ValueError("--dataset-root and --run-dir required for training/testing.")

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_preflight:
        integrity = validate(args.manifest, args.dataset_root)
        save_json(run_dir / "preflight.json", integrity)
        if integrity["issues"] or integrity["manifest_duplicate_hashes"]:
            raise ValueError("Image integrity preflight failed; see preflight.json.")
        if integrity["images_matching_manifest"] != len(split):
            raise ValueError("Source photo count does not match split.")
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    record = {
        "git_commit": git_commit,
        "architecture": args.architecture,
        "variant": args.variant,
        "preprocessing": args.preprocessing,
        "weights": WEIGHTS[args.architecture],
        "strategy": "frozen ImageNet features, mean over patches, multinomial logistic regression",
        "not_end_to_end_finetuning": True,
        "cpu_only": True,
        "seed": 42,
        "classes": classes,
        "split_sha256": sha256_file(args.split),
        "manifest_sha256": sha256_file(args.manifest),
        "threads": args.threads,
        "batch_size": args.batch_size,
        "python": sys.version,
        "versions": {name: importlib.metadata.version(name) for name
                     in ("torch", "torchvision", "scikit-learn", "numpy", "pillow")},
        "split_audit": report,
    }
    metadata_path = run_dir / "run.json"
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous != record:
            raise ValueError("Run configuration changed; start a new run directory.")
    else:
        save_json(metadata_path, record)
    validation_done = (run_dir / "validation" / "metrics.json").is_file()
    if args.evaluate_test and not validation_done:
        raise ValueError("Validate and select this run before accessing test photos.")
    if not args.evaluate_test and validation_done:
        raise FileExistsError("Validation already completed. Use a new run or --evaluate-test.")
    if args.evaluate_test and (run_dir / "test" / "metrics.json").is_file():
        raise FileExistsError("Final test already completed; do not repeat model selection.")

    encoder, transform = make_encoder(
        args.architecture, VARIANTS[args.variant][2],
        args.preprocessing, args.threads)
    cache = run_dir / "feature_cache"
    cache.mkdir(exist_ok=True)
    model_path = run_dir / "model.joblib"
    roles = ("test",) if args.evaluate_test else (
        ("val",) if model_path.is_file() else ("train", "val")
    )
    dataset = {}
    for role in roles:
        subrows = [r for r in split if r["role"] == role]
        vectors = []
        for i, row in enumerate(subrows, 1):
            vectors.append(feature_for_photo(
                row, args.dataset_root, cache, encoder, transform,
                args.variant, args.architecture, args.preprocessing,
                args.batch_size))
            if i % 25 == 0 or i == len(subrows):
                print(f"CPU feature extraction: {role} {i}/{len(subrows)}", flush=True)
        dataset[role] = (subrows, np.stack(vectors, axis=0))
    if args.evaluate_test:
        classifier = joblib.load(model_path)
        out_role = "test"
    elif model_path.is_file():
        # Interrupted after fitting: recover the finished model and validate it.
        classifier = joblib.load(model_path)
        out_role = "val"
    else:
        from threadpoolctl import threadpool_limits
        train_rows, train_features = dataset["train"]
        labels = np.array([classes.index(r["species"]) for r in train_rows])
        with threadpool_limits(limits=args.threads):
            classifier = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=300, class_weight="balanced",
                                   solver="lbfgs", random_state=42))
            classifier.fit(train_features, labels)
        # Write atomically so interrupted serialization never corrupts a model.
        temporary_model_path = run_dir / "model.joblib.tmp"
        joblib.dump(classifier, temporary_model_path)
        os.replace(temporary_model_path, model_path)
        out_role = "val"
    out = run_dir / ("test" if args.evaluate_test else "validation")
    out.mkdir(exist_ok=True)
    subset, features = dataset[out_role]
    predicted = classifier.predict(features)
    save_predictions(out / "predictions.csv", subset, predicted, classes)
    save_json(out / "metrics.json", score(subset, predicted, classes))
    print(f"Saved {out_role} predictions and image-level metrics to {out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path,
                        default=Path("experiments/photo-level/seed-42/splits.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--species", type=Path, default=Path("configs/species.csv"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--architecture", choices=ARCHITECTURES,
                        default="shufflenet_v2")
    parser.add_argument("--variant", choices=VARIANTS, default="C")
    parser.add_argument("--preprocessing", choices=("pad", "stretch"), default="pad")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Reuse a previously verified dataset; risks missing later file edits.")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate only an already-trained, validation-selected run.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and CPU threads must be positive.")
    run(args)


if __name__ == "__main__":
    main()
