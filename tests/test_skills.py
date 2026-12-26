import unittest

from services.skill_extractor import extract_skills


SKILLS_LIST = [
    "python",
    "java",
    "sql",
    "aws",
    "docker",
    "machine learning",
    "excel",
]


class SkillExtractorTests(unittest.TestCase):
    def test_finds_skills_in_made_up_resume_text(self):
        resume_text = "Alex Example used Python, SQL, and Excel on a class project."
        found = extract_skills(resume_text, SKILLS_LIST)
        self.assertEqual(found, ["python", "sql", "excel"])

    def test_matching_is_case_insensitive(self):
        found = extract_skills("Worked with PYTHON and Sql.", SKILLS_LIST)
        self.assertEqual(found, ["python", "sql"])

    def test_returns_empty_list_when_no_listed_skills_appear(self):
        found = extract_skills("Alex Example taught high school history.", SKILLS_LIST)
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
