"""Assign a role category from a job title only.

The first matching rule wins. If no rule matches, the job is "other".
Jobs labeled "other" are left out of training.
"""

import re


# Readable rules: category name, then phrases to look for in the title.
# Short words use boundaries so "rn" does not match inside another word.
RULES = [
    (
        "software",
        [
            r"software",
            r"developer",
            r"programmer",
            r"full[\s-]?stack",
            r"front[\s-]?end",
            r"back[\s-]?end",
            r"devops",
            r"site reliability",
            r"\bsre\b",
        ],
    ),
    (
        "data",
        [
            r"data scientist",
            r"data analyst",
            r"data engineer",
            r"data science",
            r"machine learning",
            r"analytics",
            r"business intelligence",
            r"\bbi\b",
        ],
    ),
    (
        "healthcare",
        [
            r"nurse",
            r"\brn\b",
            r"pharmacist",
            r"pharmacy",
            r"physician",
            r"therapist",
            r"medical",
            r"clinical",
            r"dental",
            r"dentist",
            r"caregiver",
            r"\bcna\b",
            r"surgeon",
            r"patient care",
            r"healthcare",
            r"health care",
            r"sonographer",
        ],
    ),
    (
        "sales",
        [
            r"\bsales\b",
            r"account executive",
            r"business development",
            r"account manager",
            r"salesperson",
        ],
    ),
    (
        "finance",
        [
            r"accountant",
            r"accounting",
            r"auditor",
            r"controller",
            r"financial analyst",
            r"\btax\b",
            r"bookkeeper",
            r"finance",
            r"payroll",
        ],
    ),
    (
        "customer_support",
        [
            r"customer service",
            r"customer support",
            r"call center",
            r"receptionist",
            r"client services",
        ],
    ),
    (
        "engineering",
        [
            r"electrical engineer",
            r"mechanical engineer",
            r"civil engineer",
            r"chemical engineer",
            r"quality engineer",
            r"manufacturing engineer",
            r"industrial engineer",
            r"project engineer",
            r"hardware engineer",
        ],
    ),
    (
        "skilled_trades",
        [
            r"technician",
            r"maintenance",
            r"mechanic",
            r"electrician",
            r"plumber",
            r"\bhvac\b",
            r"driver",
            r"warehouse",
            r"welder",
            r"carpenter",
        ],
    ),
]

TRAINING_LABELS = [name for name, _phrases in RULES]
OTHER_LABEL = "other"


def label_title(title):
    """Return one category for a job title."""
    text = "" if title is None else str(title).lower()
    for category, phrases in RULES:
        for phrase in phrases:
            if re.search(phrase, text):
                return category
    return OTHER_LABEL


def label_titles(titles):
    """Label a list or Series of job titles."""
    return [label_title(title) for title in titles]
