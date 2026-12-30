"""Generate a paginated PDF from the same patient report shown in the portal."""

from html import escape
from io import BytesIO
from datetime import timezone
from urllib.parse import urlsplit

from .patient import PatientReport


def render_patient_pdf(report: PatientReport) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import CondPageBreak, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer, title="MedAgentX | Medical assessment", author="MedAgentX",
        leftMargin=21 * mm, rightMargin=21 * mm, topMargin=18 * mm, bottomMargin=23 * mm,
    )
    styles = getSampleStyleSheet()
    styles["BodyText"].leading = 14
    styles["BodyText"].spaceAfter = 5
    styles["BodyText"].wordWrap = "CJK"
    styles["Heading2"].textColor = colors.HexColor("#096c69")
    styles["Heading2"].keepWithNext = True
    styles.add(ParagraphStyle(
        "SafetyWarning", parent=styles["BodyText"], textColor=colors.HexColor("#9d2f21"),
        backColor=colors.HexColor("#fff1ee"), borderColor=colors.HexColor("#d94a37"),
        borderWidth=1, borderPadding=7, spaceBefore=3, spaceAfter=9,
    ))
    story = []

    def paragraph(value, style="BodyText"):
        story.append(Paragraph(escape(str(value)).replace("\n", "<br/>"), styles[style]))

    def page_number(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor("#405264"))
        canvas.drawString(doc.leftMargin, 15 * mm, "MedAgentX | Synthetic assessment · qualified clinical review required")
        canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 15 * mm, f"Page {doc.page}")

    paragraph("Medical assessment", "Title")
    paragraph("Synthetic case")
    if report.report_id:
        paragraph(f"Report ID: {report.report_id}")
    paragraph(f"Assessment date: {report.assessed_at.astimezone(timezone.utc):%d %B %Y} (UTC)")
    safety_heading = "Urgency and important safety concerns"
    safety = report.sections.get(safety_heading, [])
    story.append(Paragraph(escape(safety_heading), styles["Heading2"]))
    if safety:
        for value in safety:
            story.append(Paragraph(escape(value), styles["SafetyWarning"] if value == report.urgent_warning else styles["BodyText"]))
    elif report.urgent_warning:
        story.append(Paragraph(escape(report.urgent_warning), styles["SafetyWarning"]))
    else:
        paragraph("No specific urgency warning was generated from the submitted information. This does not rule out an urgent condition.")
    paragraph(report.assessment_status)
    if report.notice:
        paragraph(report.notice)
    story.append(Paragraph("Complete patient-provided information", styles["Heading2"]))
    for label, value in report.facts.items():
        story.append(KeepTogether([
            Paragraph(f"<b>{escape(label)}</b>", styles["BodyText"]),
            Paragraph(escape(value).replace("\n", "<br/>"), styles["BodyText"]),
        ]))
    for heading, values in report.sections.items():
        if heading == safety_heading:
            continue
        if heading == "Medical references and limitations":
            story.append(CondPageBreak(45 * mm))
        story.append(Paragraph(escape(heading), styles["Heading2"]))
        for value in values or ["No specific information was established from the available assessment."]:
            story.append(Paragraph(escape(value).replace("\n", "<br/>"), styles["BodyText"]))
    if report.references:
        story.append(CondPageBreak(25 * mm))
        for title, url in report.references.items():
            paragraph(title)
            parsed = urlsplit(url)
            if parsed.scheme == "https" and parsed.hostname:
                story.append(Paragraph(f'<link href="{escape(url, quote=True)}">{escape(url)}</link>', styles["BodyText"]))
            else:
                paragraph("A safe web link is unavailable for this reference.")
            story.append(Spacer(1, 2 * mm))
    else:
        paragraph("No linked reference is available for this assessment.")
    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    return buffer.getvalue()
