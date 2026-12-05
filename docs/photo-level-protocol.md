# Held-out-photo recognition protocol

The approved research topic remains **Image-Based Identification of Commercial Timber Species and Their Probable End-Uses in Ibadan Wood Markets Using Transfer Learning**. The owner’s updated decision in [Issue #1](https://github.com/olami928/Nigerian-timber-cnn/issues/1) authorises this photo-level experiment. Keep the original specimen evaluation and the separate group-disjoint proposal as robustness comparisons.

## Assignment

Canonical species labels come directly from the manifest. Folder and specimen identifiers remain available for audit. Sort photos by manifest path, bucket exact hashes, then shuffle the buckets within each class with seed 42. Reserve one bucket per role. Assign the remainder to the role with the largest deficit from its per-class 70/15/15 quota, using a seeded tie order. Exact duplicates stay together. A class with fewer than three unique hashes or an exact duplicate with conflicting labels fails explicitly.

The committed [assignment](../experiments/photo-level/seed-42/splits.csv) and [audit](../experiments/photo-level/seed-42/audit.json) cover 630 training, 133 validation and 137 test photos. All 29 species appear in every role. All patches inherit their source photo’s role.

Train and test share **43 physical specimens and 95 recorded similarity groups**. Visually similar views of the same cut surface may occur across roles. Interpret results as held-out-image recognition under these conditions. Use the historical specimen-level evaluation to assess generalisation to unseen physical specimens separately.

```sh
python -m src.photo_split --output-dir /tmp/timber-photo-split
diff -r experiments/photo-level/seed-42 /tmp/timber-photo-split
python -m unittest discover -s tests -p test_photo_split.py
```

## Controlled comparisons

| Variant | Grid | Patches per photo | CNN input |
|---|---:|---:|---:|
| A | 6×8 | 48 | 112×112 |
| B | 6×8 | 48 | 224×224 |
| C | 3×4 | 12 | 112×112 |
| D | 3×4 | 12 | 224×224 |

Run A for pretrained ShuffleNetV2 and ResNet18 first. Then compare B–D against A within each architecture using the same split, image-frequency class weighting, augmentation, optimizer, batch size and training schedule. The number of training patches per epoch changes with grid size, so record this difference when interpreting the ablation. Select by validation image-level macro F1. Run test evaluation only after selecting the final run. Feature fusion is a subsequent experiment. No new accuracy results exist yet.

## CPU-first pathway (the required baseline)

GPU access is not assumed to be available. Start with the [CPU-only frozen-feature workflow](cpu-first-workflow.md), designed for a phone-controlled cloud CPU runtime and the existing 29-class photo split. This baseline computes and caches ImageNet-pretrained features from 3×4 source patches and trains a lightweight scikit-learn classifier. It is **not** the same as end-to-end fine-tuning or patch-vote aggregation, so compare methods explicitly and do not treat it as deployment-ready. Control all experiments through validation data, preserving the final test set. The separate GPU notebook below is optional and may not be usable under the owner's compute constraints.

## Colab on Android

1. Open `notebooks/mobile_training.ipynb` through Colab’s GitHub tab. Use the browser’s desktop-site option if needed.
2. Select a GPU runtime, mount Drive and set the project folder. The notebook resolves numbered first-specimen aliases. The raw images stay in Drive. Run the image preflight before training.
3. Train one architecture and variant per run. Artifacts go to a unique directory under `artifacts/photo-level` on Drive. Each run records its Git commit, exact split, class ordering, validation metrics, predictions, confusion matrix, loss curve and best checkpoint.
4. After a disconnect, restart a partial training run in a new directory. Completed checkpoints remain on Drive and can be evaluated after reconnecting with their recorded Git revision. Colab does not guarantee unattended runtime or mid-epoch recovery.
5. Once validation is reviewed, explicitly select the recorded run directory for the final test cell. Keep that test result out of subsequent model selection.
