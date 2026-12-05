"""CPU-only tests for the private Drive data plan and Kaggle notebook syntax."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.drive_dataset_sync import dataset_plan, safe_component


class DriveDatasetSyncTests(unittest.TestCase):
    def test_current_manifest_plan_matches_all_classes(self):
        plan = dataset_plan(Path("data/manifest.csv"))
        self.assertEqual(sum(map(len, plan.values())), 900)
        self.assertEqual(len(plan), 45)
        self.assertIn("arere1", plan)
        self.assertIn("teak1", plan)
        self.assertNotIn("arere", plan)
        self.assertNotIn("teak", plan)

    def test_unsafe_paths_rejected(self):
        for path in ("..", "../passwd", "x/y", r"x\y", ".hidden", ""):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    safe_component(path)

    def test_ambiguous_or_duplicated_photo_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "manifest.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream,
                                        fieldnames=["folder", "orig_name", "sha256"])
                writer.writeheader()
                record = {"folder": "afara", "orig_name": "test.png",
                          "sha256": "0" * 64}
                writer.writerow(record)
                writer.writerow(record)
            with self.assertRaisesRegex(ValueError, "Duplicate source photo"):
                dataset_plan(path)

    def test_kaggle_launcher_code_cells_compile(self):
        path = Path("notebooks/kaggle_cpu_training.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                compile(code, f"kaggle-cell-{index}", "exec")


if __name__ == "__main__":
    unittest.main()
