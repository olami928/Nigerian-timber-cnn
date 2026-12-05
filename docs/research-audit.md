# Research audit and decision log

## Scope

Undergraduate final-year research for the **Bachelor of Science in Wood and Biomaterials Engineering**, University of Ibadan. The approved topic is **Image-Based Identification of Commercial Timber Species and Their Probable End-Uses in Ibadan Wood Markets Using Transfer Learning**.

Audit baseline `9b5e73a7f52e403bafbba6720fe4d4ea9b3c2fde`. Historical records retain their original wording, dates, decisions and measured results. Current authorisation covers investigating a separate image-level evaluation protocol and additional model architectures. It does not change the historical experimental record.

## Audit findings

| Area | Evidence and implication |
|---|---|
| Dataset metadata | 900 photos, 29 categories, 45 physical specimens and 162 recorded similarity groups. The 900 recorded hashes are unique. The manifest label set and exported class order agree with the canonical species CSV. |
| Drive inventory | The Drive manifest and split CSV text match GitHub. All 900 manifest filenames were listed in Drive after mapping `arere` to `arere1` and `teak` to `teak1`. Drive also lists 37 unmanifested images in `afara`. Keep these outside the experiment pending a provenance review. This was a metadata check. Image decoding, SHA-256 verification and additional cross-group near-duplicate checks require opening the images. |
| Historical notebook | The Drive reference notebook uses PyTorch, 112×112 CNN inputs, ImageNet normalization and an adaptive average pooling design. Its validation selection shuffles individual images in the training pool. The committed split generator selects validation region groups. Reproduce published repository numbers from the saved split, corresponding code and artifacts. |
| Specimen splits | The saved folds have no shared group IDs or recorded exact hashes across roles. Train and validation share 26, 24 and 26 specimens as intended by the region-group validation design. The independent test subset comprises 611 images from 14 categories. Historical ShuffleNetV2 and ResNet18 accuracy is 12.1% and 11.3%, respectively. |
| Preprocessing | All recorded dimensions divide into the original 6×8 grid. Median source patch dimensions are 150×200, and 785 source images yield rectangular patches. Browser blur cutoff is 100 versus 171.4 in the training configuration. The held-out parity report has no verified comparison results. Preserve the deployed model, class order, input shape, config and app together until a replacement passes parity checks. |
| Paths and artifacts | The published notebook references in historical records point to files held in Drive. The historical training notebook assumes a fixed Drive mount path. Existing resume support reuses completed fold and final outputs. Interruptions within a fold can require retraining that fold. |
| Automation | The existing GitHub workflow builds an Android APK. Add a CPU CI workflow for split reproducibility, train/evaluate smoke coverage and browser preprocessing checks. The duplicate end-use JSON locations and two anomalous top-level filenames warrant a separate compatibility review before cleanup. |
| Academic description | The historical brief restricted split and architecture changes, while the previous README called the work a master's thesis. Apply the current authorisation to new work. Preserve the original brief and research records as historical evidence. |

## Decisions for new experiments

- **Protocol A** measures held-out image-group recognition. Split photos before patching. Treat existing similarity groups and repeated hashes as indivisible connected components, audit cross-group overlap, and save the assignments and seed. Use one frozen test holdout and perform model selection on the development validation partition. Emido, Epu and Mango each have seven images in two groups, so their remaining group stays in training and those three categories are absent from validation. Report exact partition coverage and macro validation metrics on the supported classes. Group-aware two-way evaluation is also defensible when hyperparameters are selected independently of its holdout.
- **Protocol B** measures recognition on unseen physical specimens. Keep the previous split file and historical measurements. Report independent-specimen results separately from both Protocol A and the optimistic within-specimen samples.
- **Patch ablation** crosses grid and input size while fixing architecture, data partitions, augmentation, weighting and other training choices. Select on validation before opening the test holdout. Compare aspect-preserving padding and a documented crop in a follow-up. Padding reduces the active image area and can introduce borders. Cropping discards edge anatomy. The physical image scale is unknown. Upsampling does not add source anatomical detail.

| Variant | Grid | Model input per patch | Patches per photo | Float32 RGB input per photo |
|---|---|---|---:|---:|
| A | 6×8 | 3×112×112 | 48 | 6.89 MiB |
| B | 6×8 | 3×224×224 | 48 | 27.56 MiB |
| C | 3×4 | 3×112×112 | 12 | 1.72 MiB |
| D | 3×4 | 3×224×224 | 12 | 6.89 MiB |

Input memory is `patches × channels × height × width × 4`. Peak GPU memory also depends on activation sizes, batch size, precision, parameters and optimizer state. A and D have equal input bytes per photo and can have different runtime and memory costs. Benchmark with identical hardware and report actual peak memory, throughput and mobile inference latency.

- **Architectures** begin with pretrained ShuffleNetV2 and ResNet18 under matched conditions. Consider the parallel feature-fusion model after controlled baseline and patch comparisons. Report added parameters, latency and overfitting risk alongside validation metrics.
- **Execution** keeps GitHub as the code and metadata source and Drive as the image and checkpoint store. Use unique Drive run directories, retain failed runs, and record code revision, manifest and split fingerprints, class order, recipes, hardware, metrics and checkpoint lineage. Colab can disconnect. Treat the dataset preflight as a CPU step and training as a separate GPU step.

## Current verification boundary

The [dataset preflight notebook](../notebooks/dataset_preflight.ipynb) runs the read-only image validator and writes a unique JSON report to Drive. An image-level split, new model weights, benchmark figures and new accuracy claims require subsequent implementation and execution. Dataset and software licensing and citation details remain pending owner confirmation.
