"""Tests for data splitting and inventory helpers."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mri_diagnosis.data import collect_images_by_subject, split_subjects


class DataSplitTests(unittest.TestCase):
    def test_split_subjects_are_disjoint(self):
        subjects = [f"subject_{i}" for i in range(20)]
        train, val, test = split_subjects(subjects, 0.7, 0.15, 0.15, seed=42)
        train_set, val_set, test_set = set(train), set(val), set(test)

        self.assertFalse(train_set & val_set)
        self.assertFalse(train_set & test_set)
        self.assertFalse(val_set & test_set)
        self.assertEqual(len(train_set) + len(val_set) + len(test_set), len(subjects))

    def test_collect_images_groups_by_subject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ms_subject = root / "MS_001" / "T2_PNG"
            norm_subject = root / "OASIS_001" / "T2_PNG"
            ms_subject.mkdir(parents=True)
            norm_subject.mkdir(parents=True)
            (ms_subject / "slice1.png").write_bytes(b"png")
            (norm_subject / "slice1.png").write_bytes(b"png")

            ms_by_subject, norm_by_subject = collect_images_by_subject(root, "T2_PNG", "OASIS")
            self.assertIn("MS_001", ms_by_subject)
            self.assertIn("OASIS_001", norm_by_subject)
            self.assertEqual(len(ms_by_subject["MS_001"]), 1)
            self.assertEqual(len(norm_by_subject["OASIS_001"]), 1)


if __name__ == "__main__":
    unittest.main()
