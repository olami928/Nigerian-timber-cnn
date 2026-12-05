import unittest

from src.image_split import audit, plan


def photo(path, group, digest, label="oak"):
    return {"path": path, "group_id": group, "sha256": digest,
            "species": label, "specimen_code": label + "_1"}


class ImageSplitTests(unittest.TestCase):
    def test_three_components_and_transitive_duplicates(self):
        rows = [photo("a", "one", "a"), photo("b", "one", "b"),
                photo("c", "two", "b"), photo("d", "three", "d"),
                photo("e", "four", "e")]
        assignments = plan(rows, ["oak"], 42)
        summary = audit(assignments, ["oak"])
        self.assertEqual({x["role"] for x in assignments[:3]}, {assignments[0]["role"]})
        self.assertEqual(summary["absent_classes"], {"train": [], "val": [], "test": []})
        self.assertEqual(assignments, plan(rows, ["oak"], 42))

    def test_two_groups_prioritize_train_and_test(self):
        rows = [photo("a", "one", "a"), photo("b", "two", "b")]
        summary = audit(plan(rows, ["oak"], 42), ["oak"])
        self.assertEqual(summary["images_by_role"], {"train": 1, "val": 0, "test": 1})

    def test_conflicting_labels_fail(self):
        rows = [photo("a", "one", "a"), photo("b", "two", "a", label="pine")]
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            plan(rows, ["oak", "pine"], 42)
