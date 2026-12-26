import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.labels import label_title


class LabelRuleTests(unittest.TestCase):
    def test_software_title(self):
        self.assertEqual(label_title("Senior Software Engineer"), "software")

    def test_healthcare_title(self):
        self.assertEqual(label_title("Registered Nurse"), "healthcare")

    def test_sales_title(self):
        self.assertEqual(label_title("Retail Sales Manager"), "sales")

    def test_unclear_title_is_other(self):
        self.assertEqual(label_title("Product Manager"), "other")

    def test_first_matching_rule_wins(self):
        # "software" is checked before the later trade/engineering rules.
        self.assertEqual(label_title("Software Engineer Technician"), "software")


if __name__ == "__main__":
    unittest.main()
