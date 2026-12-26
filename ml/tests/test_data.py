import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data import (
    add_title_labels,
    drop_other_and_conflicts,
    load_jobs_and_embeddings,
    split_by_description,
    verify_alignment,
)


TITLES = [
    "Software Engineer",
    "Registered Nurse",
    "Sales Manager",
    "Staff Accountant",
    "Customer Service Representative",
    "Data Analyst",
    "Mechanical Engineer",
    "HVAC Technician",
]


class AlignmentAndSplitTests(unittest.TestCase):
    def test_real_embeddings_line_up_with_jobs_csv(self):
        jobs, embeddings = load_jobs_and_embeddings()
        info = verify_alignment(jobs, embeddings)
        self.assertEqual(info["job_rows"], 10000)
        self.assertEqual(info["embedding_rows"], 10000)
        self.assertEqual(info["embedding_dim"], 384)
        self.assertGreater(info["duplicate_description_groups_checked"], 0)

    def test_row_count_mismatch_raises(self):
        jobs = pd.DataFrame(
            {
                "job_title": ["Software Engineer"],
                "description": ["Write Python."],
            }
        )
        embeddings = np.zeros((2, 384), dtype=np.float32)
        with self.assertRaises(ValueError):
            verify_alignment(jobs, embeddings)

    def test_duplicate_descriptions_stay_in_one_split(self):
        titles = []
        descriptions = []
        # Two copies of each description, 6 descriptions per role.
        for role_index, title in enumerate(TITLES):
            for copy_index in range(10):
                text = f"{title} description {copy_index}"
                titles.extend([title, title])
                descriptions.extend([text, text])

        jobs = pd.DataFrame({"job_title": titles, "description": descriptions})
        embeddings = np.eye(len(jobs), 384, dtype=np.float32)
        labeled = add_title_labels(jobs)
        trainable, _info = drop_other_and_conflicts(labeled)
        splits = split_by_description(trainable, embeddings, seed=42)

        frame = splits["frame"]
        for _text, group in frame.groupby(frame["description"]):
            self.assertEqual(group["split"].nunique(), 1)

        all_rows = (
            len(splits["train"]["y"])
            + len(splits["val"]["y"])
            + len(splits["test"]["y"])
        )
        self.assertEqual(all_rows, len(trainable))


if __name__ == "__main__":
    unittest.main()
