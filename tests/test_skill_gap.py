import unittest

from services.skill_extractor import extract_skills
from services.skill_gap import find_missing_skills


SKILLS_LIST = [
    "python",
    "java",
    "sql",
    "aws",
    "docker",
    "machine learning",
    "excel",
]


class SkillGapTests(unittest.TestCase):
    def test_missing_skills_are_in_the_job_but_not_the_resume(self):
        resume_text = "Alex Example used Python, SQL, and Excel."
        job_text = "Need Python, SQL, AWS, and Docker."

        resume_skills = extract_skills(resume_text, SKILLS_LIST)
        job_skills = extract_skills(job_text, SKILLS_LIST)
        missing = find_missing_skills(resume_skills, job_skills)

        self.assertEqual(resume_skills, ["python", "sql", "excel"])
        self.assertEqual(job_skills, ["python", "sql", "aws", "docker"])
        self.assertEqual(missing, ["aws", "docker"])

    def test_no_missing_skills_when_resume_covers_the_job_list(self):
        missing = find_missing_skills(["python", "sql"], ["python", "sql"])
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
