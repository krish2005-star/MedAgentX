"""Generate a paginated PDF from the patient report shared with the web UI."""

from html import escape
from io import BytesIO

from .patient import PatientReport


def render_patient_pdf(report: PatientReport) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, title="MedAgentX | Medical assessment", author="MedAgentX",
                                 leftMargin=21 * mm, rightMargin=21 * mm)
    styles = getSampleStyleSheet()
    styles["BodyText"].leading = 14
    styles["Heading2"].textColor = colors.HexColor("#096c69")
    story = []

    def paragraph(value, style="BodyText"):
        story.append(Paragraph(escape(value).replace("\n", "<br/>"), styles[style]))

    def page_number(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor("#405264"))
        canvas.drawString(doc.leftMargin, 16 * mm, "MedAgentX | Synthetic assessment")
        canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 16 * mm, f"Page {doc.page}")

    paragraph("Medical assessment", "Title")
    paragraph(f"Synthetic case · {report.assessed_at:%d %B %Y} (UTC)")
    if report.notice:
        paragraph(report.notice)
    if report.urgent_warning:
        paragraph("Urgency and safety", "Heading2")
        paragraph(report.urgent_warning)
    paragraph("Patient-reported information", "Heading2")
    for label, value in report.facts.items():
        paragraph(f"{label}: {value}")
    for heading, values in report.sections.items():
        paragraph(heading, "Heading2")
        for value in values or ["No information available."]:
            paragraph(value)
    paragraph("Medical references", "Heading2")
    for title, url in report.references.items():
        paragraph(title)
        paragraph(url)
        story.append(Spacer(1, 2 * mm))
    if not report.references:
        paragraph("No supporting reference is available for this assessment.")
    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    return buffer.getvalue()
