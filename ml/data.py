"""Load jobs and embeddings, check they line up, and split without leakage."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml.labels import OTHER_LABEL, label_title


JOBS_CSV_PATH = "data/jobs_small.csv"
EMBEDDINGS_PATH = "data/job_embeddings.npy"
SEED = 42
EMBEDDING_DIM = 384


def load_jobs_and_embeddings(jobs_path=JOBS_CSV_PATH, embeddings_path=EMBEDDINGS_PATH):
    jobs = pd.read_csv(jobs_path)
    embeddings = np.load(embeddings_path)
    return jobs, embeddings


def verify_alignment(jobs, embeddings):
    """Raise if embedding rows do not match the job CSV.

    Checks:
    - same number of rows
    - each embedding has 384 numbers
    - jobs with the exact same description have the same embedding
    """
    if len(jobs) != len(embeddings):
        raise ValueError(
            f"Row count mismatch: {len(jobs)} jobs vs {len(embeddings)} embeddings"
        )
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embeddings with shape (n, {EMBEDDING_DIM}), got {embeddings.shape}"
        )

    descriptions = jobs["description"].fillna("").astype(str)
    groups = defaultdict(list)
    for index, text in enumerate(descriptions):
        groups[text].append(index)

    checked = 0
    for _text, indexes in groups.items():
        if len(indexes) < 2:
            continue
        first = embeddings[indexes[0]]
        for index in indexes[1:]:
            if not np.allclose(embeddings[index], first, atol=1e-5):
                raise ValueError(
                    "Embeddings do not line up with jobs_small.csv: "
                    "the same description has different vectors"
                )
        checked += 1

    return {
        "job_rows": int(len(jobs)),
        "embedding_rows": int(len(embeddings)),
        "embedding_dim": int(embeddings.shape[1]),
        "duplicate_description_groups_checked": checked,
    }


def add_title_labels(jobs):
    labeled = jobs.copy()
    labeled["rule_label"] = labeled["job_title"].map(label_title)
    labeled["embed_row"] = np.arange(len(labeled))
    return labeled


def drop_other_and_conflicts(labeled):
    """Keep trainable rows. Drop 'other' and duplicate descriptions with mixed labels."""
    trainable = labeled[labeled["rule_label"] != OTHER_LABEL].copy()
    descriptions = trainable["description"].fillna("").astype(str)
    conflict_texts = set()
    for text, group in trainable.groupby(descriptions):
        if group["rule_label"].nunique() > 1:
            conflict_texts.add(text)

    keep = ~descriptions.isin(conflict_texts)
    cleaned = trainable.loc[keep].copy()
    return cleaned, {
        "other_rows": int((labeled["rule_label"] == OTHER_LABEL).sum()),
        "conflict_description_groups": len(conflict_texts),
        "conflict_rows_dropped": int((~keep).sum()),
        "trainable_rows": int(len(cleaned)),
    }


def split_by_description(labeled, embeddings, seed=SEED):
    """Split so every copy of the same description stays in one split.

    Uses 70% train, 15% validation, 15% test, stratified by title label.
    `labeled` must include embed_row so rows still point at the original embeddings.
    """
    work = labeled.copy()
    work["_description"] = work["description"].fillna("").astype(str)

    groups = (
        work.groupby("_description", as_index=False)
        .agg(rule_label=("rule_label", "first"))
    )

    train_groups, temp_groups = train_test_split(
        groups,
        test_size=0.30,
        random_state=seed,
        stratify=groups["rule_label"],
    )
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.50,
        random_state=seed,
        stratify=temp_groups["rule_label"],
    )

    split_for = {}
    for text in train_groups["_description"]:
        split_for[text] = "train"
    for text in val_groups["_description"]:
        split_for[text] = "val"
    for text in test_groups["_description"]:
        split_for[text] = "test"

    work["split"] = work["_description"].map(split_for)
    if work["split"].isna().any():
        raise ValueError("Some rows were not assigned to a split")

    split_counts = work.groupby("_description")["split"].nunique()
    if int(split_counts.max()) != 1:
        raise ValueError("A duplicate description was split across sets")

    def take(name):
        rows = work[work["split"] == name]
        idx = rows["embed_row"].to_numpy()
        return {
            "X": embeddings[idx],
            "y": rows["rule_label"].to_numpy(),
            "rows": rows,
        }

    return {
        "train": take("train"),
        "val": take("val"),
        "test": take("test"),
        "frame": work,
    }
