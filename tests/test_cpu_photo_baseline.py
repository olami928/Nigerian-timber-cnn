"""Metadata-only CPU baseline checks: these never need images or a GPU."""
import unittest
from copy import deepcopy
from pathlib import Path

from src.cpu_photo_baseline import check_split, read_csv


class CPUPhotoBaselineTests(unittest.TestCase):
    def test_committed_photo_split_has_all_classes(self):
        rows = read_csv(Path("experiments/photo-level/seed-42/splits.csv"))
        classes = [r["slug"] for r in sorted(
            read_csv(Path("configs/species.csv")), key=lambda x: int(x["id"]))]
        report = check_split(rows, classes)
        self.assertEqual(report["image_counts"], {"train": 630, "val": 133, "test": 137})
        self.assertTrue(report["source_paths_and_hashes_disjoint"])
        self.assertEqual(len(report["class_counts"]), 29)
        self.assertGreater(report["train_test_shared_specimens"], 0)
        self.assertGreater(report["train_test_shared_groups"], 0)

    def test_rejects_same_photo_in_two_roles(self):
        rows = [
            self.sample("p1", "a" * 64, "train"),
            self.sample("p2", "b" * 64, "val"),
            self.sample("p3", "c" * 64, "test"),
        ]
        check_split(rows, ["afara"])
        broken = deepcopy(rows)
        broken[2]["sha256"] = broken[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            check_split(broken, ["afara"])

    def test_rejects_missing_partition_class(self):
        rows = [
            self.sample("p1", "a" * 64, "train"),
            self.sample("p2", "b" * 64, "val"),
            self.sample("p3", "c" * 64, "val"),
        ]
        with self.assertRaisesRegex(ValueError, "Missing species in test"):
            check_split(rows, ["afara"])

    def test_rejects_repeated_source_path(self):
        rows = [
            self.sample("same", "a" * 64, "train"),
            self.sample("p2", "b" * 64, "val"),
            self.sample("same", "c" * 64, "test"),
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate or missing source"):
            check_split(rows, ["afara"])

    @staticmethod
    def sample(path, digest, role):
        return {"path": path, "sha256": digest, "role": role,
                "species": "afara", "specimen_code": "afara_1",
                "group_id": "afara_1_g0"}


if __name__ == "__main__":
    unittest.main()
