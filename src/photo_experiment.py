"""Train and evaluate the controlled held-out-photo baselines."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.data import resolve_image_path
from src.evaluate import calculate_metrics, predict_test_images
from src.model import get_model
from src.photo_split import allocate, audit, read_csv
from src.train import (
    TimberPatchDataset, build_data_loader, compute_class_weights, get_transforms,
    load_class_names, set_seed, train_fold,
)
from src.validate_images import validate

VARIANTS = {"A": (6, 8, 112), "B": (6, 8, 224), "C": (3, 4, 112), "D": (3, 4, 224)}
ARCHITECTURES = {"shufflenet_v2": "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1",
                 "resnet18": "ResNet18_Weights.IMAGENET1K_V1"}
MANIFEST = Path("data/manifest.csv")
SPECIES = Path("configs/species.csv")
SPLIT = Path("experiments/photo-level/seed-42/splits.csv")
SEED = 42
BATCH = 32


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def prepare(dataset_root):
    classes = load_class_names(SPECIES)
    split = read_csv(SPLIT)
    audit(split, classes)
    if split != allocate(read_csv(MANIFEST), classes, SEED):
        raise ValueError("Saved split differs from the deterministic seed-42 assignment.")
    photos = pd.DataFrame(split)
    photos["image_path"] = [
        str(resolve_image_path(dataset_root / row.folder / row.orig_name))
        for row in photos.itertuples(index=False)
    ]
    photos["fold"] = 0
    photos["eval_group"] = "held_out_image"
    return photos, classes


def evaluate(model, photos, classes, device, variant, partition, output):
    rows, cols, size = VARIANTS[variant]
    images = photos.loc[photos["role"] == partition]
    predictions, _ = predict_test_images(
        model, images, classes, device, BATCH, 2,
        grid_rows=rows, grid_cols=cols, image_size=size,
    )
    frame = pd.DataFrame(predictions)
    truth, predicted = frame["true_species"], frame["prediction"]
    frame.to_csv(output / "predictions.csv", index=False)
    write_json(output / "metrics.json", calculate_metrics(frame, "true_species", "prediction"))
    write_json(output / "per_class.json", classification_report(
        truth, predicted, labels=classes, output_dict=True, zero_division=0
    ))
    pd.DataFrame(confusion_matrix(truth, predicted, labels=classes),
                 index=classes, columns=classes).to_csv(output / "confusion.csv")


def train(args, photos, classes, device):
    output = args.run_dir
    arch, variant = args.arch, args.variant
    rows, cols, size = VARIANTS[variant]
    output.mkdir(parents=True)
    integrity = validate(MANIFEST, args.dataset_root)
    write_json(output / "image_validation.json", integrity)
    if integrity["issues"]:
        raise ValueError("Image verification failed. See image_validation.json.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    settings = {
        "git_commit": commit, "architecture": arch, "pretrained_weights": ARCHITECTURES[arch],
        "variant": variant, "grid": [rows, cols], "input_resolution": size,
        "seed": SEED, "class_order": classes, "batch_size": BATCH,
        "manifest_sha256": integrity["manifest_sha256"],
        "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
        "hardware": torch.cuda.get_device_name(device),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchvision", "pillow", "numpy", "scikit-learn", "pandas")},
        "optimizer": "AdamW", "stage_epochs": [10, 20], "learning_rates": [0.001, 0.0001],
        "loss": "image-frequency-weighted cross-entropy", "aggregation": "majority",
        "preprocessing": "bilinear square resize and ImageNet normalization",
        "augmentation": "training only: ±10 degree rotation and horizontal/vertical flips",
    }
    write_json(output / "run.json", settings)
    shutil.copyfile(SPLIT, output / "splits.csv")
    labels = {name: index for index, name in enumerate(classes)}
    train_transform, val_transform = get_transforms(img_size=size)
    inputs = photos.assign(path=photos["image_path"])
    loaders = [
        build_data_loader(TimberPatchDataset(inputs, "role", role, labels, rows, cols, transform),
                          BATCH, role == "train", 2, SEED)
        for role, transform in (("train", train_transform), ("val", val_transform))
    ]
    weights = compute_class_weights(photos, "role", len(classes), labels)
    model = get_model(arch, len(classes))
    model, history = train_fold(model, *loaders, weights, device)
    torch.save(model.state_dict(), output / "best.pt")
    write_json(output / "history.json", history)
    log = pd.DataFrame(history["history"])
    axis = log[["train_loss", "val_loss"]].plot(xlabel="Epoch index", ylabel="Loss")
    axis.figure.savefig(output / "loss.png", bbox_inches="tight")
    plt.close(axis.figure)
    validation = output / "validation"
    validation.mkdir()
    evaluate(model, photos, classes, device, variant, "val", validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arch", choices=ARCHITECTURES, default="shufflenet_v2")
    parser.add_argument("--variant", choices=VARIANTS, default="A")
    parser.add_argument("--evaluate-selected", action="store_true",
                        help="Evaluate a completed, validation-selected checkpoint on the untouched test set.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Select a Colab GPU runtime.")
    device = torch.device("cuda")
    set_seed(SEED)
    photos, classes = prepare(args.dataset_root)
    if not args.evaluate_selected:
        train(args, photos, classes, device)
        return

    settings = json.loads((args.run_dir / "run.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (settings["git_commit"] != commit or settings["class_order"] != classes or
            hashlib.sha256(SPLIT.read_bytes()).hexdigest() != settings["split_sha256"]):
        raise ValueError("Use the recorded code commit, split, and class ordering for testing.")
    if not (args.run_dir / "validation" / "metrics.json").is_file():
        raise ValueError("Complete and review validation before evaluating the selected run.")
    if validate(MANIFEST, args.dataset_root)["issues"]:
        raise ValueError("Drive images differ from the verified source manifest.")
    model = get_model(settings["architecture"], len(classes), pretrained=False).to(device)
    model.load_state_dict(torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True))
    output = args.run_dir / "test"
    output.mkdir()
    evaluate(model, photos, classes, device, settings["variant"], "test", output)


if __name__ == "__main__":
    main()
