"""Stage 8: Markdown and Publication-Grade CJK PDF Report Exporter (ReportLab)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _register_cjk_font(font_path: Optional[str]) -> str:
    """Register a TrueType CJK font (or fallback to built-in STSong-Light CID font)."""
    font_name = "DataPulseCJK"
    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name
    if font_path and Path(font_path).exists() and font_path.lower().endswith(".ttf"):
        try:
            pdfmetrics.registerFont(TTFont(font_name, font_path))
            return font_name
        except Exception:
            pass
    # Universal ReportLab built-in Simplified Chinese fallback
    cid_name = "STSong-Light"
    if cid_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(cid_name))
    return cid_name


def _inline_md_to_rl(text: str) -> str:
    """Convert inline Markdown (**bold**, *italic*, `code`) cleanly to ReportLab XML markup."""
    escaped = escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    escaped = re.sub(r"`([^`]+)`", r'<font color="#1B4F72"><b>\1</b></font>', escaped)
    return escaped


def _parse_md_table(lines: List[str]) -> List[List[str]]:
    rows: List[List[str]] = []
    for idx, line in enumerate(lines):
        stripped = line.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        # Skip separator row (--- | :---:)
        if idx == 1 and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
            continue
        rows.append(cells)
    return rows


def export_markdown_to_pdf(
    markdown_text: str,
    pdf_path: Path,
    base_dir: Path,
    font_path: Optional[str] = None,
) -> Path:
    """Render a Markdown report (with tables & embedded PNG charts) into a crisp A4 PDF."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    font_name = _register_cjk_font(font_path)

    page_w, _ = A4
    margin = 1.8 * cm
    content_w = page_w - 2 * margin

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DPTitle",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=17.5,
        leading=23,
        textColor=colors.HexColor("#102A43"),
        alignment=TA_LEFT,
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "DPH2",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=13,
        leading=18,
        textColor=colors.HexColor("#1B4F72"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h3_style = ParagraphStyle(
        "DPH3",
        parent=styles["Heading3"],
        fontName=font_name,
        fontSize=10.8,
        leading=15,
        textColor=colors.HexColor("#2471A3"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "DPBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=14.5,
        textColor=colors.HexColor("#1F2933"),
        spaceAfter=4,
    )
    quote_style = ParagraphStyle(
        "DPQuote",
        parent=body_style,
        fontSize=8.8,
        leading=13,
        leftIndent=10,
        textColor=colors.HexColor("#486581"),
        backColor=colors.HexColor("#F0F4F8"),
        borderPadding=5,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "DPBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=3,
    )
    caption_style = ParagraphStyle(
        "DPCaption",
        parent=body_style,
        fontSize=8.4,
        leading=11.5,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#52606D"),
        spaceAfter=8,
    )
    cell_style = ParagraphStyle(
        "DPCell",
        parent=body_style,
        fontSize=7.8,
        leading=10.8,
        spaceAfter=0,
    )
    header_cell_style = ParagraphStyle(
        "DPHeaderCell",
        parent=cell_style,
        textColor=colors.white,
    )

    story = []
    lines = markdown_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#CBD2D9")))
            story.append(Spacer(1, 5))
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            story.append(Paragraph(_inline_md_to_rl(stripped[2:].strip()), title_style))
            story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1B4F72")))
            story.append(Spacer(1, 6))
            i += 1
            continue
        if stripped.startswith("## "):
            story.append(Paragraph(_inline_md_to_rl(stripped[3:].strip()), h2_style))
            i += 1
            continue
        if stripped.startswith("### "):
            story.append(Paragraph(_inline_md_to_rl(stripped[4:].strip()), h3_style))
            i += 1
            continue

        # Image: ![caption](path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            cap, rel = img_match.group(1), img_match.group(2)
            img_file = (base_dir / rel) if not Path(rel).is_absolute() else Path(rel)
            if img_file.exists():
                try:
                    with PILImage.open(img_file) as pim:
                        iw, ih = pim.size
                    aspect = ih / max(iw, 1)
                    target_w = min(content_w, 16.8 * cm)
                    target_h = target_w * aspect
                    max_h = 10.5 * cm
                    if target_h > max_h:
                        target_h = max_h
                        target_w = target_h / max(aspect, 1e-6)
                    story.append(Spacer(1, 4))
                    story.append(Image(str(img_file), width=target_w, height=target_h))
                    if cap:
                        story.append(Paragraph(_inline_md_to_rl(cap), caption_style))
                except Exception:
                    pass
            i += 1
            # Skip immediately following italicized caption line if duplicate
            if i < len(lines) and lines[i].strip().startswith("*") and lines[i].strip().endswith("*"):
                i += 1
            continue

        # Markdown Table block
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            parsed = _parse_md_table(tbl_lines)
            if parsed:
                n_cols = max(len(r) for r in parsed)
                norm_rows = [r + [""] * (n_cols - len(r)) for r in parsed]
                rl_data = []
                for r_idx, row in enumerate(norm_rows):
                    st = header_cell_style if r_idx == 0 else cell_style
                    rl_data.append([Paragraph(_inline_md_to_rl(cell), st) for cell in row])
                col_w = content_w / max(n_cols, 1)
                tbl = Table(rl_data, colWidths=[col_w] * n_cols, repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4F72")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9E2EC")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(Spacer(1, 4))
                story.append(tbl)
                story.append(Spacer(1, 6))
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            story.append(Paragraph("<br/>".join(_inline_md_to_rl(ql) for ql in q_lines), quote_style))
            continue

        # Bullet or numbered list
        if stripped.startswith("- ") or stripped.startswith("* ") or re.match(r"^\d+\.\s+", stripped):
            bullet_txt = re.sub(r"^(?:[-*]|\d+\.)\s+", "", stripped)
            prefix = "• " if stripped[0] in ("-", "*") else stripped.split(".", 1)[0] + ". "
            story.append(Paragraph(prefix + _inline_md_to_rl(bullet_txt), bullet_style))
            i += 1
            continue

        # Italicized caption line
        if stripped.startswith("*") and stripped.endswith("*") and len(stripped) > 2:
            story.append(Paragraph(_inline_md_to_rl(stripped.strip("*")), caption_style))
            i += 1
            continue

        # Regular paragraph
        story.append(Paragraph(_inline_md_to_rl(stripped), body_style))
        i += 1

    def _draw_footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(colors.HexColor("#627D98"))
        canvas.drawString(margin, 1.0 * cm, "DataPulse-Agent | AI-Driven Large-Scale Data Analysis Report")
        canvas.drawRightString(page_w - margin, 1.0 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="DataPulse-Agent Automated Data Analysis Report",
        author="SZ2608016 樊伟杰 & SZ2608026 王宏远",
    )
    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return pdf_path
