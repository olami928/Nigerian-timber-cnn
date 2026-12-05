# Android Kaggle CPU setup — private Google Drive images

This is a CPU-only workflow. **No T4, CUDA, Colab, laptop or phone download of the 900 images is required.** The mobile operator opens Kaggle from their Android browser; Kaggle's remote CPU downloads the images after private authorisation. GitHub remains the version-controlled source of code; the existing Google Drive folder remains the authoritative source for timber photographs.

## Prerequisites

- A free Kaggle account and a **Private** Kaggle Notebook. Open https://www.kaggle.com/code in Chrome; choose **Desktop site** if you cannot see Settings or notebook cells. Select **Accelerator: None** and enable **Internet** if it is disabled.
- A Google Cloud project with **Google Drive API enabled**, and a service account permitted to read the dataset. You can do this on your phone at https://console.cloud.google.com/iam-admin/serviceaccounts and https://console.cloud.google.com/apis/library/drive.googleapis.com. Account/project availability or setup requirements vary; no cloud billing plan is assumed.
- Download the service account's small **JSON credential file** (not the timber images) from the service account's **Keys** page. The JSON contains a `client_email`; in the Google Drive sharing menu add that address as a **Viewer only** on the precise `patch_ready_dataset` folder: https://drive.google.com/drive/folders/1TDhOO_jL9aqVTkabpjXqLxKuO9IZa_8R. Keep the folder restricted—**do not enable "Anyone with the link."**
- In the Kaggle Notebook, open **Add-ons / Secrets** (menu wording can vary), create a secret labelled `TIMBER_DRIVE_SERVICE_ACCOUNT_JSON`, paste the JSON credential as its value, and allow the Notebook to access it. **Never paste keys into a notebook cell, GitHub issue, commit, or chat.** Revoke/delete the service-account key after completing the authorised run if it is not needed longer.

Kaggle's private notebook storage is separate from Drive and GitHub. This notebook does *not* grant Kaggle access to your Google account—only to the selected image folder via the service account's permission.

## Start on your phone

1. Open the version-controlled [Kaggle CPU launcher](../notebooks/kaggle_cpu_training.ipynb) on the `research/cpu-first-photo-baseline` branch. Import it into a **private** Kaggle Notebook (or copy individual cells if the import option is unavailable).
2. Set the runtime to **CPU (Accelerator: None)**, and enable Internet for cloning code, accessing Drive, and fetching ImageNet pretrained weights. The notebook prints the exact Git commit used.
3. Run the GitHub checkout cell and CPU dependency check. It runs `python -m src.cpu_photo_baseline --audit-only` with **no private images**.
4. After setting up the Drive secret, run the connectivity check: it copies and SHA-256-verifies **two photos only** to `/kaggle/working/patch_ready_dataset`.
5. Change `COPY_ALL_IMAGES = True` to approve copying the complete verified 900-photo dataset from Drive to Kaggle's cloud CPU. This transfer remains **cloud-to-cloud**; it does not consume your phone's storage. The copy is read-only on Drive and resumable within the current Kaggle session.
6. Change `VERIFY_FULL_DATASET = True` and run the 900-image integrity check. It must report **900 matching source photographs** with no issues.
7. Change `RUN_TRAINING = True` and start the CPU baseline. Default: ShuffleNetV2, 3×4 source patches, 112×112 input, mean-pooled frozen image features, class-balanced logistic regression. It does **not** need a GPU. Use separate `RUN_ID` values for alternative configurations.
8. After saving the Kaggle output privately, compare **validation macro F1** for the completed baseline runs. Only then set `RUN_FINAL_TEST = True` for the selected run, and report the historical unseen-specimen result separately.

## What is—and is not—automatically synchronized

- **GitHub → Kaggle:** the notebook clones the exact research code branch and records a Git commit SHA. The split CSV, label order and Python source come from the repository.
- **Drive → Kaggle:** `src/drive_dataset_sync.py` reads the manifest and privately transfers only the expected files, verifying original SHA-256 hashes and handling the known folder aliases (`arere`→`arere1`, `teak`→`teak1`). Originals remain in Drive.
- **Kaggle outputs:** save a **private Kaggle notebook version** to preserve a completed run. Runtime `/kaggle/working` files are ephemeral until persisted. A notebook interrupted before saving may lose completed feature caches; a new session does not automatically restore a previous working directory.
- **Kaggle → GitHub/Drive:** not yet automatic. Model files and sensitive image-derived feature caches should not be pushed into the *public* GitHub repository. A subsequent explicitly authorised workflow can upload selected lightweight experimental summaries to GitHub and large model outputs to a separate private Drive folder. Do not claim results were synchronized if they remain only in a Kaggle session.

**Security and research limitations:** The image-level train/test splits share physical specimens and visual similarity groups. This setup evaluates *held-out image recognition*, not *unseen timber-specimen generalization*. Avoid sharing screenshots of credentials or publishing image data without confirming research permissions.

## If a Google Cloud service account is not available

Use a private Kaggle Dataset as a one-time staging source, or an authenticated CPU notebook environment with direct Drive mounting. Do not make the Drive folder public. These alternatives require different one-time authorisation and data-transfer steps, but **no GPU**.

## Why start with CPU frozen features?

Repeated full CNN backpropagation is expensive on shared CPUs. A frozen ImageNet backbone only needs forward passes; photo-level features are cached once, and a lightweight 29-class classifier is trained separately. Compare its accuracy/macro F1 with controlled alternatives. The new model is a research baseline rather than a drop-in replacement for the existing ONNX Android app.

This workflow has metadata-only automated tests. **Real cloud image transfer and training remain unverified until the user authorises the private data connection and runs the notebook.**
