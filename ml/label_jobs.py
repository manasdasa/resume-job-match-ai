"""Print title-rule counts and save 100 random labeled jobs for hand checking.

Usage:
    python ml/label_jobs.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data import JOBS_CSV_PATH, add_title_labels, load_jobs_and_embeddings
from ml.labels import OTHER_LABEL, TRAINING_LABELS


REVIEW_CSV_PATH = Path("data/label_review_100.csv")
SEED = 42


def category_counts(labeled):
    counts = labeled["rule_label"].value_counts()
    ordered = TRAINING_LABELS + [OTHER_LABEL]
    return [(name, int(counts.get(name, 0))) for name in ordered]


def main():
    jobs, _embeddings = load_jobs_and_embeddings(JOBS_CSV_PATH, "data/job_embeddings.npy")
    labeled = add_title_labels(jobs)

    print("Role counts from job titles:")
    for name, count in category_counts(labeled):
        print(f"  {name:18} {count}")
    print(f"  {'total':18} {len(labeled)}")
    print()
    print("Jobs labeled 'other' are left out of training.")

    sample = labeled.sample(n=100, random_state=SEED).copy()
    review = pd.DataFrame(
        {
            "job_title": sample["job_title"],
            "company": sample["company"],
            "location": sample["location"],
            "rule_label": sample["rule_label"],
            "your_label": "",
        }
    )
    REVIEW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(REVIEW_CSV_PATH, index=False)
    print(f"Wrote {REVIEW_CSV_PATH} with a blank your_label column.")


if __name__ == "__main__":
    main()
