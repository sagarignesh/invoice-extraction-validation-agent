"""Programmatic generator for realistic PDF and image sample invoices covering all validation scenarios."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from backend.config import settings


def _draw_invoice_image(
    lines: list[str],
    width: int = 1240,
    height: int = 1650,
    rotate_deg: float = 0.0,
    blur_radius: float = 0.0,
    low_res_scale: float = 1.0,
) -> Image.Image:
    """Render clean or degraded scanned invoice text onto a PIL Image."""
    img = Image.new("RGB", (width, height), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("arial.ttf", 34)
        font_body = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    y = 70
    for idx, line in enumerate(lines):
        if line == "---":
            draw.line([(60, y + 10), (width - 60, y + 10)], fill=(180, 185, 195), width=2)
            y += 28
            continue
        fnt = font_title if idx == 0 else font_body
        draw.text((70, y), line, fill=(25, 30, 40), font=fnt)
        y += 42 if idx == 0 else 34

    if abs(rotate_deg) > 0.1:
        img = img.rotate(rotate_deg, expand=True, fillcolor=(245, 245, 245))
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    if 0.2 <= low_res_scale < 1.0:
        small = img.resize(
            (int(img.width * low_res_scale), int(img.height * low_res_scale)),
            Image.Resampling.BILINEAR,
        )
        img = small
    return img


def _save_text_pdf(out_path: Path, pages_lines: list[list[str]]) -> None:
    """Create a digital PDF with selectable text."""
    doc = fitz.open()
    for page_lines in pages_lines:
        page = doc.new_page(width=612, height=792)
        y = 52
        for idx, line in enumerate(page_lines):
            if line == "---":
                page.draw_line((42, y + 4), (570, y + 4), color=(0.75, 0.78, 0.82), width=0.8)
                y += 14
                continue
            fontsize = 16 if idx == 0 else 10.5
            fontname = "cour" if "  " in line else "helv"
            page.insert_text((45, y), line, fontsize=fontsize, fontname=fontname, color=(0.1, 0.12, 0.18))
            y += 24 if idx == 0 else 16
    doc.save(str(out_path))
    doc.close()


def _save_scanned_pdf(out_path: Path, lines: list[str], rotate_deg: float = 2.0) -> None:
    """Create an image-only scanned PDF (no selectable text layer)."""
    img = _draw_invoice_image(lines, rotate_deg=rotate_deg, blur_radius=0.6)
    tmp_png = out_path.with_suffix(".tmp.png")
    img.save(tmp_png, format="PNG")
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, filename=str(tmp_png))
    doc.save(str(out_path))
    doc.close()
    tmp_png.unlink(missing_ok=True)


def generate_all_sample_invoices(target_dir: Optional[Path] = None) -> list[Path]:
    """Generate all 10+ sample invoice scenarios into sample_invoices/."""
    out_dir = target_dir or settings.sample_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Complete valid invoice
    p1 = out_dir / "01_complete_invoice.pdf"
    _save_text_pdf(
        p1,
        [
            [
                "ABC Technologies Inc.",
                "450 Lexington Ave, New York, NY 10017",
                "Email: billing@abctech.example.com",
                "Phone: +1 212-555-0190",
                "Tax ID: US-EIN-94-3829102",
                "---",
                "Invoice Number: INV-10025",
                "Invoice Date: 2026-12-01",
                "Due Date: 2026-12-31",
                "Purchase Order Number: PO-7784",
                "Currency: USD",
                "---",
                "Bill To: XYZ Corporation",
                "100 Market Street, Newark, NJ 07102",
                "Customer Tax ID: US-NJ-551029",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "Software Services            2      500.00        1000.00",
                "Cloud Support Plan           1      250.00        250.00",
                "---",
                "Subtotal: 1250.00",
                "Tax (8%): 100.00",
                "Discount: 0.00",
                "Shipping: 0.00",
                "Total Amount: 1350.00",
                "Amount Due: 1350.00",
            ]
        ],
    )
    created.append(p1)

    # 2. Missing invoice number
    p2 = out_dir / "02_missing_invoice_number.pdf"
    _save_text_pdf(
        p2,
        [
            [
                "Apex Cloud Solutions",
                "200 Pine Street, Seattle, WA 98101",
                "Email: accounts@apexcloud.example.com",
                "Tax ID: US-WA-778812",
                "---",
                "Invoice Date: 2026-11-15",
                "Due Date: 2026-12-15",
                "Currency: USD",
                "---",
                "Bill To: Meridian Retail LLC",
                "55 Congress Ave, Austin, TX 78701",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "API Gateway Hosting          3      100.00        300.00",
                "---",
                "Subtotal: 300.00",
                "Tax (10%): 30.00",
                "Total Amount: 330.00",
            ]
        ],
    )
    created.append(p2)

    # 3. Missing vendor information
    p3 = out_dir / "03_missing_vendor_info.pdf"
    _save_text_pdf(
        p3,
        [
            [
                "Invoice Number: INV-20410",
                "Invoice Date: 2026-11-20",
                "Due Date: 2026-12-20",
                "Currency: USD",
                "---",
                "Bill To: Northstar Logistics",
                "780 Harbor Blvd, Miami, FL 33131",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "Warehouse Audit              4      150.00        600.00",
                "---",
                "Subtotal: 600.00",
                "Tax (5%): 30.00",
                "Total Amount: 630.00",
            ]
        ],
    )
    created.append(p3)

    # 4. Incorrect tax calculation
    p4 = out_dir / "04_incorrect_tax_calculation.pdf"
    _save_text_pdf(
        p4,
        [
            [
                "Vertex Analytics Ltd",
                "12 Bishopsgate, London, UK",
                "Email: finance@vertex.example.co.uk",
                "VAT Number: GB992817263",
                "---",
                "Invoice Number: INV-30991",
                "Invoice Date: 2026-11-22",
                "Due Date: 2026-12-22",
                "Currency: GBP",
                "---",
                "Bill To: Thames Media Group",
                "44 Fleet Street, London, UK",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "Data Pipeline License        5      200.00        1000.00",
                "---",
                "Subtotal: 1000.00",
                "Tax (20%): 120.00",
                "Total Amount: 1120.00",
            ]
        ],
    )
    created.append(p4)

    # 5. Invalid date
    p5 = out_dir / "05_invalid_date.pdf"
    _save_text_pdf(
        p5,
        [
            [
                "Horizon Consulting Group",
                "900 Peachtree St, Atlanta, GA 30309",
                "Email: billing@horizon.example.com",
                "Tax ID: US-GA-883712",
                "---",
                "Invoice Number: INV-40112",
                "Invoice Date: 2026-13-45",
                "Due Date: 2026-12-30",
                "Currency: USD",
                "---",
                "Bill To: Delta Manufacturing",
                "15 Industrial Pkwy, Detroit, MI 48201",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "Strategy Workshop            2      400.00        800.00",
                "---",
                "Subtotal: 800.00",
                "Tax (6%): 48.00",
                "Total Amount: 848.00",
            ]
        ],
    )
    created.append(p5)

    # 6. Scanned PDF invoice (image-only PDF)
    p6 = out_dir / "06_scanned_invoice.pdf"
    _save_scanned_pdf(
        p6,
        [
            "Summit Hardware Supply",
            "310 Oak Ridge Rd, Denver, CO 80202",
            "Email: orders@summithardware.example.com",
            "Phone: 303-555-0144",
            "Tax ID: US-CO-442190",
            "---",
            "Invoice Number: INV-50820",
            "Invoice Date: 2026-11-18",
            "Due Date: 2026-12-18",
            "Currency: USD",
            "---",
            "Bill To: FrontRange Builders",
            "880 Platte St, Denver, CO 80204",
            "---",
            "Description                  Qty    Unit Price    Line Total",
            "Industrial Sensors           10     45.00         450.00",
            "Mounting Brackets            5      20.00         100.00",
            "---",
            "Subtotal: 550.00",
            "Tax (8%): 44.00",
            "Total Amount: 594.00",
        ],
        rotate_deg=1.8,
    )
    created.append(p6)

    # 7. Low-quality invoice image (PNG, slightly rotated, blurred & lower resolution)
    p7 = out_dir / "07_low_quality_image.png"
    img_lq = _draw_invoice_image(
        [
            "BlueWave Logistics",
            "77 Pier Ave, San Diego, CA 92101",
            "Email: billing@bluewave.example.com",
            "---",
            "Invoice Number: INV-60045",
            "Invoice Date: 2026-11-10",
            "Currency: USD",
            "---",
            "Bill To: Pacific Imports Co.",
            "19 Harbor Way, Long Beach, CA 90802",
            "---",
            "Description                  Qty    Unit Price    Line Total",
            "Freight Handling             3      200.00        600.00",
            "---",
            "Subtotal: 600.00",
            "Tax (7%): 42.00",
            "Total Amount: 642.00",
        ],
        rotate_deg=-2.5,
        blur_radius=1.1,
        low_res_scale=0.65,
    )
    img_lq.save(p7, format="PNG")
    created.append(p7)

    # 8. Multi-page PDF invoice
    p8 = out_dir / "08_multipage_invoice.pdf"
    _save_text_pdf(
        p8,
        [
            [
                "Enterprise Systems Corp.",
                "500 Howard St, San Francisco, CA 94105",
                "Email: ar@entsys.example.com",
                "Tax ID: US-CA-9981234",
                "---",
                "Invoice Number: INV-70700",
                "Invoice Date: 2026-11-28",
                "Due Date: 2026-12-28",
                "Purchase Order Number: PO-9910",
                "Currency: USD",
                "---",
                "Bill To: Global FinTech Partners",
                "250 Hudson St, New York, NY 10013",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "Kubernetes Cluster Setup     1      1200.00       1200.00",
                "Security Audit Phase 1       4      250.00        1000.00",
            ],
            [
                "Enterprise Systems Corp. (Page 2)",
                "Invoice Number: INV-70700",
                "---",
                "Description                  Qty    Unit Price    Line Total",
                "Load Testing Suite           2      150.00        300.00",
                "---",
                "Subtotal: 2500.00",
                "Tax (10%): 250.00",
                "Shipping: 0.00",
                "Discount: 100.00",
                "Total Amount: 2650.00",
                "Amount Due: 2650.00",
            ],
        ],
    )
    created.append(p8)

    # 9. Duplicate invoice numbers (same vendor)
    dup_lines = [
        "Nova Design Studio",
        "18 Mercer St, New York, NY 10013",
        "Email: hello@novadesign.example.com",
        "Tax ID: US-NY-610293",
        "---",
        "Invoice Number: INV-80888",
        "Invoice Date: 2026-11-25",
        "Due Date: 2026-12-25",
        "Currency: USD",
        "---",
        "Bill To: Beacon Health Inc.",
        "400 Boylston St, Boston, MA 02116",
        "---",
        "Description                  Qty    Unit Price    Line Total",
        "UX Redesign Sprint           2      750.00        1500.00",
        "---",
        "Subtotal: 1500.00",
        "Tax (8%): 120.00",
        "Total Amount: 1620.00",
    ]
    p9a = out_dir / "09_duplicate_invoice_a.pdf"
    p9b = out_dir / "09_duplicate_invoice_b.pdf"
    _save_text_pdf(p9a, [dup_lines])
    _save_text_pdf(p9b, [dup_lines])
    created.extend([p9a, p9b])

    # 10. Missing total amount (JPG image)
    p10 = out_dir / "10_missing_total_amount.jpg"
    img_no_total = _draw_invoice_image(
        [
            "Orion Marketing Agency",
            "85 Broad St, New York, NY 10004",
            "Email: billing@orionmkt.example.com",
            "Tax ID: US-NY-718291",
            "---",
            "Invoice Number: INV-90512",
            "Invoice Date: 2026-11-29",
            "Due Date: 2026-12-29",
            "Currency: USD",
            "---",
            "Bill To: Sterling Foods Co.",
            "330 Wabash Ave, Chicago, IL 60611",
            "---",
            "Description                  Qty    Unit Price    Line Total",
            "Campaign Management          1      900.00        900.00",
            "---",
            "Subtotal: 900.00",
            "Tax (8%): 72.00",
        ]
    )
    img_no_total.save(p10, format="JPEG", quality=92)
    created.append(p10)

    return created


if __name__ == "__main__":
    files = generate_all_sample_invoices()
    for f in files:
        print(f"Generated: {f}")
