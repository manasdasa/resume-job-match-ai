import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services.match_explainer import (
    GEMINI_MODEL,
    UNAVAILABLE,
    explain_job_matches,
)


JOBS = [
    {
        "title": "Python Developer",
        "company": "Acme",
        "location": "Austin, TX",
        "score": 0.61,
        "description": "Need Python and SQL.",
    },
    {
        "title": "Data Analyst",
        "company": "Beta",
        "location": "Dallas, TX",
        "score": 0.72,
        "description": "Need Excel and SQL.",
    },
]


class FakeInteractions:
    def __init__(self, output_text=None, error=None):
        self.output_text = output_text
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(output_text=self.output_text)


class FakeClient:
    def __init__(self, output_text=None, error=None):
        self.interactions = FakeInteractions(output_text=output_text, error=error)


def success_payload():
    # Return job 2 first to prove mapping uses job_number, not list order.
    return json.dumps(
        {
            "explanations": [
                {
                    "job_number": 2,
                    "explanation": "This analyst role fits the Excel and SQL background.",
                },
                {
                    "job_number": 1,
                    "explanation": "This developer role fits the Python experience.",
                },
            ]
        }
    )


class MatchExplainerTests(unittest.TestCase):
    def test_success_maps_explanations_by_job_number(self):
        client = FakeClient(output_text=success_payload())
        result = explain_job_matches("Python and SQL resume", JOBS, client=client)

        self.assertEqual(len(client.interactions.calls), 1)
        call = client.interactions.calls[0]
        self.assertEqual(call["model"], GEMINI_MODEL)
        self.assertIs(call["store"], False)
        self.assertEqual(result[0]["explanation"], "This developer role fits the Python experience.")
        self.assertEqual(result[1]["explanation"], "This analyst role fits the Excel and SQL background.")
        self.assertEqual(result[0]["score"], 0.61)

    def test_missing_key_returns_unavailable(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            result = explain_job_matches("Python resume", JOBS, client=None)

        self.assertEqual(result[0]["explanation"], UNAVAILABLE)
        self.assertEqual(result[1]["explanation"], UNAVAILABLE)
        self.assertEqual(result[0]["title"], "Python Developer")

    def test_timeout_returns_unavailable(self):
        client = FakeClient(error=TimeoutError("timed out"))
        result = explain_job_matches("Python resume", JOBS, client=client)
        self.assertEqual(result[0]["explanation"], UNAVAILABLE)
        self.assertEqual(result[1]["explanation"], UNAVAILABLE)

    def test_rate_limit_returns_unavailable(self):
        err = RuntimeError("rate limited")
        err.status_code = 429
        client = FakeClient(error=err)
        result = explain_job_matches("Python resume", JOBS, client=client)
        self.assertEqual(result[0]["explanation"], UNAVAILABLE)

    def test_bad_json_returns_unavailable(self):
        client = FakeClient(output_text="this is not json")
        result = explain_job_matches("Python resume", JOBS, client=client)
        self.assertEqual(result[0]["explanation"], UNAVAILABLE)
        self.assertEqual(result[1]["title"], "Data Analyst")


if __name__ == "__main__":
    unittest.main()
