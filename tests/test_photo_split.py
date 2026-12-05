import tempfile
import unittest
from pathlib import Path

from src.data import resolve_image_path
from src.photo_split import FIELDS, allocate, audit, read_csv


class PhotoSplitTests(unittest.TestCase):
    def test_committed_split_matches_manifest_and_has_full_coverage(self):
        source = read_csv(Path("data/manifest.csv"))
        classes = [row["slug"] for row in read_csv(Path("configs/species.csv"))]
        assigned = allocate(source, classes, 42)
        self.assertEqual(assigned, allocate(reversed(source), classes, 42))
        self.assertEqual(assigned, read_csv(Path("experiments/photo-level/seed-42/splits.csv")))
        self.assertEqual(len(assigned), 900)
        self.assertEqual({r["path"]: tuple(r[k] for k in FIELDS) for r in assigned},
                         {r["path"]: tuple(r[k] for k in FIELDS) for r in source})
        report = audit(assigned, classes)
        self.assertEqual(report["image_counts"], {"train": 630, "val": 133, "test": 137})
        self.assertEqual(report["class_counts"]["emido"], {"train": 5, "val": 1, "test": 1})
        self.assertEqual({r["species"] for r in assigned if r["folder"] in {"awun", "awun2", "awun3"}},
                         {"awun"})

    def test_duplicate_hashes_stay_together(self):
        rows = [row for row in read_csv(Path("data/manifest.csv")) if row["species"] == "emido"]
        rows[1]["sha256"] = rows[0]["sha256"]
        split = allocate(rows, ["emido"], 42)
        self.assertEqual(split[0]["role"], split[1]["role"])
        audit(split, ["emido"])
        split[1]["role"] = next(role for role in ("train", "val", "test") if role != split[0]["role"])
        with self.assertRaisesRegex(ValueError, "cross-role hash"):
            audit(split, ["emido"])

    def test_first_specimen_path_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            actual = Path(temporary) / "arere1" / "test.png"
            actual.parent.mkdir()
            actual.touch()
            self.assertEqual(resolve_image_path(actual.parent.with_name("arere") / actual.name), actual)
