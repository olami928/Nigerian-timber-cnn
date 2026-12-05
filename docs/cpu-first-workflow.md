# CPU-first held-out-photo baseline (no GPU required)

> **Status:** new exploratory research pathway. This is not an improvement claim, not the historical end-to-end ShuffleNetV2 checkpoint, and not yet compatible with the browser/Android ONNX app. The approved thesis title and the historical unseen-specimen evaluation remain unchanged.

## Policy

All essential research tasks must be possible on CPU-only compute without CUDA, T4 credits, or paid GPU service. Use a GPU only as an optional acceleration if one becomes available; **do not make a GPU a prerequisite** to dataset auditing, 29-class training, model selection or reporting.

This project keeps code and small versioned split manifests on GitHub, while original photographs and model outputs remain outside the repository. A CPU host must have both a checkout of this branch (or the eventual merged version) and read access to the same dataset stored in Google Drive. Codex Cloud is primarily for code changes; do not assume it has access to the private Drive files or a persistent training machine. GitHub's standard CPU runners can test the code but cannot read the private Drive dataset without separate, secure authentication. Never publish the images or Drive credentials just to automate a run.

## CPU strategy

1. Load a pretrained **ShuffleNetV2** or **ResNet18** from torchvision using an explicitly recorded ImageNet weights version; force `torch.device("cpu")`, `eval()`, and no gradients.
2. Split each original photo into 3×4 **12 larger patches** for the first resource-efficient baseline. Compare legacy 6×8/112, 6×8/224 and 3×4/224 only after the initial CPU run is valid.
3. Transform each patch with aspect-ratio-preserving padding (default) or the original square stretch, process with small batches and average the feature vectors to obtain one embedding **per photograph**.
4. Store each photograph's embedding in an atomic, restart-safe `.npy` cache under the unique run directory. When a CPU session stops, rerun the exact same command to resume feature extraction; completed photo embeddings are reused.
5. Fit a **class-balanced logistic regression** classifier to the 29-category training embeddings; assess it on validation photos using accuracy, macro F1, MCC, per-class recall and confusion matrix. Do not use test results for model selection.
6. Explicitly select a validated run before running `--evaluate-test`. This evaluates test photos only; no re-training on test data occurs.

This is **frozen feature transfer learning**, not end-to-end CNN training. The head is a scikit-learn classifier rather than the project's previous 29-class PyTorch head. It may be faster on a CPU, but still requires a potentially long, one-time pass through thousands of patches. There is **no guaranteed improvement in accuracy**. Larger `224×224` input variants can be especially expensive on CPU; keep them as optional subsequent experiments.

The main image-level split has **630 train / 133 validation / 137 test original photos**, with all 29 categories represented. The test and training partitions share **43 physical specimens and 95 similarity groups**. Consequently, these results measure **held-out-image recognition**, not reliability on genuinely unseen timber specimens. Keep the historical specimen-independent results as a separate benchmark. The current photo split preserves exact hashes within each role but similarity groups can overlap. Do not overstate generalisation.

## Run on a CPU cloud machine

Start with the version-controlled [Android Kaggle CPU launcher](../notebooks/kaggle_cpu_training.ipynb) and [setup guide](kaggle-cpu-android.md): it can authenticate privately to the already existing Drive photo folder and copy verified photographs **cloud-to-cloud**, with no download to the Android device. Other authorised CPU hosts are also supported. Running this code does **not** require Colab. Google Drive's original image folder must be made accessible to that environment; this script does not transfer private data itself. Check free-tier quotas and permitted dataset access before attempting large runs.

From a GitHub checkout of this branch, with dependencies from `requirements.txt` installed, first run the metadata-only check:

```bash
python -m src.cpu_photo_baseline --audit-only
```

Provide the mounted dataset root, **not** a location on your phone:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m src.cpu_photo_baseline \
  --dataset-root "/path/to/patch_ready_dataset" \
  --run-dir "/persistent/storage/timber-runs/cpu-shufflenet-C-pad-001" \
  --architecture shufflenet_v2 \
  --variant C --preprocessing pad --batch-size 4 --threads 2
```

Use a *new empty run directory* when changing the variant, architecture, preprocessing, split, or code commit. Re-run the exact command if a session ends before the embeddings are complete. The cached features are keyed by photo path, SHA-256, architecture, variant and preprocessing. A default full-image preflight checks image hashes and dimensions before processing. `--skip-preflight` exists only for an already verified, unchanged dataset.

Compare a second architecture by changing the architecture and unique run directory; choose the model using **validation macro F1**. Do not choose by examining the final test images.

After deciding which completed run is best **using validation only**, the final command is:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m src.cpu_photo_baseline \
  --dataset-root "/path/to/patch_ready_dataset" \
  --run-dir "/persistent/storage/timber-runs/cpu-shufflenet-C-pad-001" \
  --architecture shufflenet_v2 \
  --variant C --preprocessing pad --batch-size 4 --threads 2 \
  --evaluate-test
```

The script requires a validated run, identical code commit, manifest and split hash before evaluating the final test images.

## Outputs

- `run.json`: source commit, split/manifest SHA-256, model configuration, dependency versions, CPU settings and class order.
- `preflight.json`: original-image integrity check.
- `feature_cache/*.npy`: restart-safe per-photo frozen embeddings.
- `model.joblib`: fitted 29-class scikit-learn logistic-regression head.
- `validation/metrics.json`, `validation/predictions.csv`: held-out validation results.
- `test/metrics.json`, `test/predictions.csv`: only after explicit test command.

**Privacy:** do not commit original photos, private Drive tokens, `model.joblib`, large embedding caches or derived personal metadata. Joblib artifacts must only be loaded from runs you created and trust.

**Deployment:** this baseline cannot be substituted directly into `app/model/model.onnx`. A later reviewed step must implement an equivalent predictor for deployment, verify preprocessing and class order, and test inference parity. Keep the existing research prototype unchanged.

## Automated tests

The lightweight test `tests/test_cpu_photo_baseline.py` checks the split using only committed metadata, not the 900 private images. GitHub Actions CPU runners can run it without CUDA or credentials. Actual feature extraction and model training require a CPU machine authorised to read the dataset; do not claim those steps have been run until their logs exist.
