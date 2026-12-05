# Current compute constraint (owner decision, 5 December 2026)

**No GPU access may ever become available.** Every essential new experiment must have a CPU-only path, runnable from a phone-controlled cloud CPU machine. Do not require CUDA, T4 quotas, Colab, or paid GPU resources. Start with the frozen-feature baseline in `src/cpu_photo_baseline.py` and `docs/cpu-first-workflow.md`, then justify any more expensive CPU experiment by validation evidence. GPU-accelerated fine-tuning is optional, not a required research milestone. Keep the separate historical model and deployment files unchanged until a tested replacement is approved.

# Timber ID project: instructions for coding agents

The owner’s updated decision in [Issue #1](https://github.com/olami928/Nigerian-timber-cnn/issues/1) authorises a separate class-stratified original-photo study and controlled patch ablations. For this study, follow [the photo-level protocol](docs/photo-level-protocol.md). The historical phase, split, and architecture rules below describe the original study. Preserve its results and artifacts.

The full instructions are in @AGENT_BRIEF_timber_id.md. Read that file completely before doing anything.

Short rules (the brief has the detail):

- Work in phases P0 to P6 and STOP after each one. Wait for the owner to say "go".
- Never invent citations, species names, uses, or results. If something is missing, ask.
- Never modify or delete the image data. Keep a backup before changing anything.
- Models: ShuffleNetV2 (primary) and ResNet18 (comparison). MobileNetV2 must never appear.
- Splits are by specimen, not by image. Run the leak audit for every fold.
- Return and show only valid documented uses from `species_enduse.json`.
- Start with Phase 0 only: summarise the notebook, list conflicts and open questions, then stop.
