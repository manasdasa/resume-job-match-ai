import unittest

import numpy as np

from services.similarity import calculate_match_score


class FakeModel:
    """Return fixed vectors so the test never downloads MiniLM."""

    def __init__(self, resume_vec, job_vec):
        self.resume_vec = np.array(resume_vec, dtype=float)
        self.job_vec = np.array(job_vec, dtype=float)

    def encode(self, texts, convert_to_numpy=True):
        return np.vstack([self.resume_vec, self.job_vec])


class SimilarityTests(unittest.TestCase):
    def test_identical_vectors_score_100(self):
        model = FakeModel([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        score = calculate_match_score("made up resume", "made up job", model)
        self.assertEqual(score, 100.0)

    def test_orthogonal_vectors_score_0(self):
        model = FakeModel([1.0, 0.0], [0.0, 1.0])
        score = calculate_match_score("made up resume", "made up job", model)
        self.assertEqual(score, 0.0)

    def test_zero_vector_scores_0(self):
        model = FakeModel([0.0, 0.0], [1.0, 0.0])
        score = calculate_match_score("made up resume", "made up job", model)
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
