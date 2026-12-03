"""Generate a downloadable PDF report from any TruthLens result (ReportLab)."""

import io
from datetime import datetime
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.explain import PROBABILITY_DISCLAIMER

_NONLATIN_NOTE = ("Note: the built-in PDF font cannot render some scripts (e.g. Urdu, Arabic, Hindi); "
                  "such characters appear as '?'. Use the on-screen result for the full text.")


_ASCII_PUNCT = str.maketrans({
    "—": "--",
    "–": "-",
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "•": "*",
    "\u00a0": " ",
})


def _clean(value: Any, limit: int = 600) -> str:
    """Normalize punctuation, escape for ReportLab, and replace non-Latin-1 glyphs."""
    s = str(value if value is not None else "")[:limit].translate(_ASCII_PUNCT)
    s = "".join(ch if ord(ch) < 256 else "?" for ch in s)
    return escape(s)


def _band(prob: float) -> colors.Color:
    return colors.HexColor("#dc2626") if prob >= 60 else colors.HexColor("#d97706") if prob >= 40 else colors.HexColor("#059669")


def _table(rows: List[List[str]], widths: List[float]) -> Table:
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
    ]))
    return t


def build_report(result: Dict[str, Any]) -> bytes:
    """Render a result dict (text/image/pdf/video/privacy/factcheck) into PDF bytes."""
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#1d4ed8"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=10, textColor=colors.HexColor("#0f172a"))
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#475569"))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="TruthLens Report", author="TruthLens")
    s: List[Any] = []
    modality = str(result.get("modality", "analysis")).upper()
    s.append(Paragraph("TruthLens Analysis Report", h1))
    s.append(Paragraph(f"{_clean(modality)} analysis &middot; generated {datetime.now():%Y-%m-%d %H:%M}", small))
    s.append(Spacer(1, 6))

    verdict = result.get("verdict") or result.get("overall_verdict") or result.get("risk_level")
    s.append(Paragraph(f"<b>Verdict:</b> {_clean(verdict)}", body))
    if "ai_probability" in result:
        ai, real = float(result["ai_probability"]), float(result.get("real_probability", 100 - float(result["ai_probability"])))
        s.append(Spacer(1, 4))
        t = Table([["AI-generated", "Real / Human", "Confidence", "Uncertain band"],
                   [f"{ai:.1f}%", f"{real:.1f}%", f"{result.get('confidence', 'n/a')}%", "40% - 60%"]],
                  colWidths=[40 * mm] * 4)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("FONTSIZE", (0, 1), (-1, 1), 13), ("TEXTCOLOR", (0, 1), (0, 1), _band(ai)),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1"))]))
        s.append(t)
        if (result.get("uncertain_band") or {}).get("in_band"):
            s.append(Paragraph("This score falls inside the uncertain band; treat the result as inconclusive.", small))
    if "misinformation_risk_pct" in result:
        s.append(Paragraph(f"<b>Misinformation risk:</b> {_clean(result['misinformation_risk_pct'])}%", body))
    if "risk_score" in result:
        s.append(Paragraph(f"<b>Privacy risk score:</b> {_clean(result['risk_score'])}/100 "
                           f"({_clean(result.get('total_findings', 0))} findings)", body))
    if result.get("category_label"):
        s.append(Paragraph(f"<b>Image category:</b> {_clean(result['category_label'])}", body))

    if result.get("reasons"):
        s.append(Paragraph("Key reasons", h2))
        for r in result["reasons"]:
            s.append(Paragraph(f"&bull; {_clean(r)}", body))

    if result.get("signal_breakdown"):
        s.append(Paragraph("Signal breakdown", h2))
        rows = [["Signal", "AI score", "Weight", "Detail"]]
        for sig in result["signal_breakdown"]:
            rows.append([Paragraph(_clean(sig["name"]), small),
                         f"{sig['score']}%" if sig.get("score") is not None else "n/a",
                         f"{sig.get('weight_pct', 0)}%", Paragraph(_clean(sig.get("detail", ""), 160), small)])
        s.append(_table(rows, [58 * mm, 20 * mm, 18 * mm, 78 * mm]))

    if modality == "PDF" and result.get("pages"):
        s.append(Paragraph("Page-wise results", h2))
        rows = [["Page", "Words", "Text AI", "Images", "Image AI"]]
        for p in result["pages"]:
            rows.append([p["page"], p["words"], f"{p['text_ai']}%" if p.get("text_ai") is not None else "-",
                         p["images"], f"{p['image_ai']}%" if p.get("image_ai") is not None else "-"])
        s.append(_table(rows, [20 * mm, 25 * mm, 30 * mm, 25 * mm, 30 * mm]))

    if modality == "VIDEO" and result.get("frames"):
        s.append(Paragraph("Frame timeline", h2))
        rows = [["Time (s)", "AI %", "Verdict"]] + [
            [f["timestamp_sec"], f"{f['ai_probability']}%", Paragraph(_clean(f["verdict"], 40), small)]
            for f in result["frames"]
        ]
        s.append(_table(rows, [30 * mm, 30 * mm, 80 * mm]))

    if modality == "PRIVACY" and result.get("by_category"):
        s.append(Paragraph("Findings by category (values masked)", h2))
        rows = [["Category", "Count", "Masked examples"]] + [[c["label"], c["count"], Paragraph(_clean(", ".join(c["examples"])), small)] for c in result["by_category"]]
        s.append(_table(rows, [45 * mm, 20 * mm, 100 * mm]))

    if modality == "FACTCHECK":
        s.append(Paragraph("Claims checked", h2))
        for c in result.get("claims", []):
            s.append(Paragraph(f"<b>{_clean(c['verdict'])}</b> ({c['confidence']}%) &mdash; {_clean(c['claim'], 300)}", body))
            s.append(Paragraph(_clean(c.get("explanation", "")), small))
            for e in c.get("evidence", [])[:4]:
                s.append(Paragraph(f"&nbsp;&nbsp;source: {_clean(e.get('url', ''), 120)}", small))
        if result.get("how_to_verify"):
            s.append(Paragraph("How to verify this yourself", h2))
            for i, step in enumerate(result["how_to_verify"], 1):
                s.append(Paragraph(f"{i}. {_clean(step)}", body))

    s.append(Spacer(1, 12))
    s.append(Paragraph("Disclaimer", h2))
    s.append(Paragraph(_clean(PROBABILITY_DISCLAIMER, 1000), small))
    s.append(Paragraph(_clean(_NONLATIN_NOTE, 400), small))
    s.append(Paragraph("Privacy: this report was generated in memory and is not stored on the server.", small))
    doc.build(s)
    return buf.getvalue()
