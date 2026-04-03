from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_MD = PROJECT_ROOT / "artifacts" / "Aerial_Object_Classification_Model_Report.md"
REPORT_PDF = PROJECT_ROOT / "artifacts" / "Aerial_Object_Classification_Model_Report.pdf"


def parse_markdown_sections(text: str):
    lines = text.splitlines()
    sections = []
    for line in lines:
        if line.startswith("# "):
            sections.append(("title", line[2:].strip()))
        elif line.startswith("## "):
            sections.append(("heading", line[3:].strip()))
        elif line.strip():
            sections.append(("body", line.strip()))
    return sections


def build_pdf():
    content = REPORT_MD.read_text(encoding="utf-8")
    sections = parse_markdown_sections(content)

    doc = SimpleDocTemplate(
        str(REPORT_PDF),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    heading_style = styles["Heading2"]
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        leading=15,
        spaceAfter=8,
    )

    story = []
    for kind, text in sections:
        safe_text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if kind == "title":
            story.append(Paragraph(safe_text, title_style))
            story.append(Spacer(1, 0.2 * inch))
        elif kind == "heading":
            story.append(Paragraph(safe_text, heading_style))
            story.append(Spacer(1, 0.08 * inch))
        else:
            story.append(Paragraph(safe_text, body_style))

    doc.build(story)
    print(f"Saved PDF report to {REPORT_PDF}")


if __name__ == "__main__":
    build_pdf()
