"""The write-up has hard rules in the brief: <= 800 words, fixed section order, header fields."""
import re
import unittest
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "SUBMISSION.md"
SECTIONS = ["1. Problem Definition", "2. Solution Approach", "3. User Interface Design",
            "4. System Architecture", "5. Invariants", "6. Empirical Benchmarks",
            "7. Trade-Off Analysis", "8. AI Assistance Audit Log"]


@unittest.skipUnless(DOC.exists(), "SUBMISSION.md not present (partial copy)")
class Submission(unittest.TestCase):
    def setUp(self):
        self.text = DOC.read_text(encoding="utf-8")

    def test_word_limit_under_every_counting_method(self):
        self.assertLessEqual(len(self.text.split()), 800)
        self.assertLessEqual(len(re.findall(r"\b[\w'-]+\b", self.text)), 800)
        self.assertLessEqual(len(re.findall(r"[A-Za-z0-9']+", self.text)), 800)

    def test_header_fields_present(self):
        for field in ("Candidate Name:", "Institution & Roll Identifier:", "GitHub Repository Link:", "Target Commit Hash:"):
            self.assertIn(field, self.text)
        self.assertTrue(self.text.startswith("# Problem 3"))

    def test_sections_present_and_in_order(self):
        pos = [self.text.find("## " + s) for s in SECTIONS]
        self.assertTrue(all(p >= 0 for p in pos), pos)
        self.assertEqual(pos, sorted(pos))

    def test_repo_layout_matches_brief(self):
        root = DOC.parent
        if not (root / "Dockerfile").exists():
            self.skipTest("not a full repo checkout")
        for name in ("README.md", "SUBMISSION.md", "Dockerfile", "src", "tests"):
            self.assertTrue((root / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
