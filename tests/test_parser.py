import tempfile
import unittest
from pathlib import Path

from services.resume_parser import extract_resume_text


def write_tiny_pdf(path, text):
    """Write a one-page PDF with made-up resume text."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length %d >> stream\n" % len(content) + content + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf += obj
    xref_pos = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n"
    for off in offsets[1:]:
        pdf += b"%010d 00000 n \n" % off
    pdf += b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref_pos
    Path(path).write_bytes(pdf)


class ParserTests(unittest.TestCase):
    def test_extract_resume_text_reads_made_up_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "made_up_resume.pdf"
            write_tiny_pdf(pdf_path, "Alex Example Python SQL Excel")
            text = extract_resume_text(str(pdf_path))

        self.assertIn("Alex Example", text)
        self.assertIn("Python", text)
        self.assertIn("SQL", text)
        self.assertIn("Excel", text)


if __name__ == "__main__":
    unittest.main()
