"""PDF (ReportLab) and CSV report generation for scan history and individual diagnoses."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.app.config import settings
from backend.app.models.db_models import DiseaseInfo, PlantScan, PredictionResult


def generate_scan_pdf(
    scan: PlantScan,
    prediction: PredictionResult,
    disease_info: DiseaseInfo | None,
) -> Path:
    """Create a polished diagnostic PDF report for a single scan record."""
    out_path = settings.reports_dir / f"floraguard_scan_{scan.id}.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FGTitle",
        parent=styles["Heading1"],
        textColor=colors.HexColor("#052E16"),
        fontSize=20,
        spaceAfter=6,
    )
    sub_style = ParagraphStyle(
        "FGSub",
        parent=styles["Normal"],
        textColor=colors.HexColor("#16A34A"),
        fontSize=10,
        spaceAfter=14,
    )
    sec_style = ParagraphStyle(
        "FGSec",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#052E16"),
        fontSize=13,
        spaceBefore=12,
        spaceAfter=6,
    )

    story = [
        Paragraph("FloraGuard AI — Diagnostic Report", title_style),
        Paragraph(
            f"Plant Disease Detection Using MobileNetV2 • Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            sub_style,
        ),
    ]

    summary_data = [
        ["Scan ID", str(scan.id)],
        ["Filename", scan.original_filename],
        ["Scan Date", scan.created_at.strftime("%Y-%m-%d %H:%M UTC")],
        ["Crop Species", prediction.crop],
        ["Predicted Condition", prediction.disease],
        ["Health Status", "Healthy" if prediction.is_healthy else "Diseased"],
        ["Model Confidence", f"{prediction.confidence * 100:.2f}%"],
        ["Uncertainty Flag", "Uncertain — Manual Review Recommended" if prediction.is_uncertain else "Passed Threshold"],
        ["Model Version", prediction.model_version],
        ["Inference Runtime", f"{prediction.inference_engine} ({prediction.inference_time_ms:.1f} ms)"],
    ]
    tbl = Table(summary_data, colWidths=[5.5 * cm, 11 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ECFDF5")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#052E16")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BBF7D0")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 0.4 * cm))

    # Optional embedded saved leaf or Grad-CAM overlay image
    img_paths = []
    if scan.stored_image_path and Path(scan.stored_image_path).exists():
        img_paths.append(("Uploaded Leaf Image", scan.stored_image_path))
    if prediction.gradcam_path and Path(prediction.gradcam_path).exists():
        img_paths.append(("Grad-CAM Overlay", prediction.gradcam_path))
    if img_paths:
        story.append(Paragraph("Visual Analysis", sec_style))
        cells = []
        labels = []
        for lbl, p in img_paths:
            cells.append(RLImage(p, width=7.2 * cm, height=7.2 * cm))
            labels.append(lbl)
        img_tbl = Table([labels, cells], colWidths=[8 * cm] * len(cells))
        img_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(img_tbl)

    # Top-3 predictions
    if prediction.top_k_json:
        story.append(Paragraph("Top-3 Model Predictions", sec_style))
        top_rows = [["Rank", "Crop", "Condition", "Confidence"]]
        for i, item in enumerate(prediction.top_k_json[:3], 1):
            top_rows.append(
                [
                    str(i),
                    str(item.get("crop", "")),
                    str(item.get("disease", "")),
                    f"{float(item.get('confidence', 0)) * 100:.2f}%",
                ]
            )
        top_tbl = Table(top_rows, colWidths=[1.8 * cm, 4.2 * cm, 7 * cm, 3.5 * cm])
        top_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#052E16")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(top_tbl)

    # Disease encyclopedia details
    if disease_info:
        story.append(Paragraph("Disease Profile & Guidance", sec_style))
        story.append(Paragraph(disease_info.description, styles["Normal"]))
        for title, items in (
            ("Common Symptoms", disease_info.symptoms),
            ("Likely Causes", disease_info.causes),
            ("Prevention Methods", disease_info.prevention),
            ("General Management", disease_info.management),
        ):
            if items:
                story.append(Spacer(1, 0.2 * cm))
                story.append(Paragraph(f"<b>{title}:</b>", styles["Normal"]))
                for it in items:
                    story.append(Paragraph(f"• {it}", styles["Normal"]))

    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            "<i>Disclaimer: FloraGuard AI provides decision-support screening only. "
            "Grad-CAM highlights influential regions rather than validated lesion segmentation. "
            "Confirm critical agricultural actions with a certified local agronomist.</i>",
            ParagraphStyle("Disc", parent=styles["Normal"], fontSize=8, textColor=colors.gray),
        )
    )

    doc.build(story)
    return out_path


def build_history_csv(scans: Iterable[PlantScan]) -> str:
    """Serialize scan history rows into RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "scan_id",
            "created_at",
            "filename",
            "crop",
            "disease",
            "is_healthy",
            "confidence",
            "is_uncertain",
            "model_version",
            "inference_time_ms",
        ]
    )
    for s in scans:
        p = s.prediction
        writer.writerow(
            [
                s.id,
                s.created_at.isoformat(),
                s.original_filename,
                p.crop if p else "",
                p.disease if p else "",
                p.is_healthy if p else "",
                f"{p.confidence:.5f}" if p else "",
                p.is_uncertain if p else "",
                p.model_version if p else "",
                f"{p.inference_time_ms:.2f}" if p else "",
            ]
        )
    return buf.getvalue()
