import io
import re
from datetime import datetime
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _clean_markdown_for_pdf(text: str) -> str:
    # Escape XML entities first, then apply light formatting tags for ReportLab Paragraph
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", safe)
    safe = safe.replace("\n", "<br/>")
    return safe


def generate_consultation_pdf(conversation: Dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"CuraAI Consultation Summary - {conversation.get('title', 'Session')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CuraTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#064E3B"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "CuraSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    disclaimer_style = ParagraphStyle(
        "CuraDisclaimer",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#7C2D12"),
        backColor=colors.HexColor("#FEF3C7"),
        borderPadding=8,
        spaceAfter=12,
    )
    role_user_style = ParagraphStyle(
        "RoleUser",
        parent=styles["Heading4"],
        fontSize=10,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=2,
    )
    role_ai_style = ParagraphStyle(
        "RoleAI",
        parent=styles["Heading4"],
        fontSize=10,
        textColor=colors.HexColor("#047857"),
        spaceBefore=8,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "CuraBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )

    story = []
    story.append(Paragraph("CuraAI – Consultation Summary", title_style))
    created = conversation.get("created_at", "")
    updated = conversation.get("updated_at", "")
    exported_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    meta_table = Table(
        [
            ["Consultation Title", conversation.get("title", "Healthcare Consultation")],
            ["Session ID", conversation.get("id", "-")],
            ["Created At", created],
            ["Last Updated", updated],
            ["Exported On", exported_at],
        ],
        colWidths=[42 * mm, 130 * mm],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ECFDF5")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#065F46")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<b>IMPORTANT NOTICE:</b> This document contains <b>user-reported information</b> and "
            "<b>AI-generated general educational healthcare guidance</b> from CuraAI. "
            "It is <b>NOT</b> an official medical report, clinical record, prescription, or medical diagnosis. "
            "Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.",
            disclaimer_style,
        )
    )

    story.append(Paragraph("Conversation Transcript", styles["Heading2"]))
    story.append(Spacer(1, 4))

    messages = conversation.get("messages", [])
    if not messages:
        story.append(Paragraph("No messages recorded in this consultation.", subtitle_style))
    else:
        for msg in messages:
            role = msg.get("role", "user")
            ts = msg.get("created_at", "")
            label = f"User ({ts})" if role == "user" else f"CuraAI Assistant ({ts})"
            story.append(Paragraph(label, role_user_style if role == "user" else role_ai_style))
            story.append(Paragraph(_clean_markdown_for_pdf(msg.get("content", "")), body_style))

    doc.build(story)
    return buffer.getvalue()
