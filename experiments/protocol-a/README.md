# Protocol A provisional holdout

Regenerate from the committed manifest with Python 3.12.

```sh
python -m src.image_split --manifest data/manifest.csv --species configs/species.csv --seed 42 --output-dir protocol-a-check
```

The checked-in compact CSV records each photo's role. The full generated CSV also records the metadata and connected-component ID. The test partition covers 29 categories. Validation covers 26 because Emido, Epu and Mango each have two components. Test and training share 31 physical specimens. This protocol estimates recognition on held-out image groups.

This is a provisional assignment based on recorded groups and hashes. Before training, verify the actual image bytes and review potentially overlapping cross-group images without reference to model performance. If that audit identifies additional linked groups, record the evidence, regenerate under a new version and freeze the resulting assignment before model development.
