"""Document ingestion, validation, PDF-to-image rendering, and OpenCV preprocessing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import pymupdf as fitz
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import settings

logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """Raised when an uploaded document is invalid, corrupted, or unsupported."""


@dataclass
class ProcessedPage:
    """Represents a single rendered and preprocessed document page."""

    page_number: int
    raw_image_rgb: np.ndarray
    preprocessed_image: np.ndarray
    preview_path: Optional[Path] = None
    native_pdf_text: str = ""
    is_scanned_estimate: bool = True
    blur_score: float = 0.0
    skew_angle_deg: float = 0.0
    quality_warnings: list[str] = field(default_factory=list)


@dataclass
class ProcessedDocument:
    """Container for all pages and metadata of an ingested invoice file."""

    source_filename: str
    stored_path: Path
    document_type: str  # "pdf" | "image"
    page_count: int
    pages: list[ProcessedPage]
    warnings: list[str] = field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    """Strip directory parts and unsafe characters from an uploaded filename."""
    base = Path(filename or "invoice").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "invoice"


def validate_file_upload(filename: str, content: bytes) -> str:
    """Validate file extension, size, and magic header bytes without executing content."""
    if not filename:
        raise DocumentProcessingError("Uploaded file is missing a filename.")

    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise DocumentProcessingError(
            f"Unsupported file format '{ext}'. Allowed formats: {', '.join(settings.allowed_extensions)}"
        )

    if not content:
        raise DocumentProcessingError(f"Uploaded file '{sanitize_filename(filename)}' is empty.")

    if len(content) > settings.max_file_size_bytes:
        raise DocumentProcessingError(
            f"File '{sanitize_filename(filename)}' exceeds the {settings.max_file_size_mb} MB limit."
        )

    # Verify file signature (magic bytes) to prevent spoofed file extensions
    if ext == ".pdf":
        if not content.lstrip()[:5].startswith(b"%PDF-"):
            raise DocumentProcessingError("File does not have a valid PDF signature.")
        return "pdf"

    if ext in {".jpg", ".jpeg"}:
        if not content.startswith(b"\xff\xd8\xff"):
            raise DocumentProcessingError("File does not have a valid JPEG signature.")
        return "image"

    if ext == ".png":
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise DocumentProcessingError("File does not have a valid PNG signature.")
        return "image"

    raise DocumentProcessingError(f"Unsupported file format '{ext}'.")


def estimate_blur_score(gray: np.ndarray) -> float:
    """Estimate image sharpness via variance of the Laplacian (higher is sharper)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate minor document skew angle in degrees within [-15, 15]."""
    try:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Dilate horizontally to merge characters into text lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        coords = np.column_stack(np.where(dilated > 0))
        if len(coords) < 150:
            return 0.0
        # Swap (row, col) -> (x, y) for minAreaRect
        pts = coords[:, ::-1].astype(np.float32)
        angle = cv2.minAreaRect(pts)[-1]
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle
        if abs(angle) < 0.4 or abs(angle) > 15.0:
            return 0.0
        return float(round(angle, 2))
    except Exception:
        return 0.0


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center with white border padding."""
    if abs(angle_deg) < 0.4:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    border_val = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def preprocess_image_for_ocr(image_rgb: np.ndarray) -> tuple[np.ndarray, float, float, list[str]]:
    """
    Preprocess an RGB image to improve OCR accuracy on rotated, blurred, or low-quality scans.

    Returns:
        (preprocessed_bgr_image, blur_score, skew_angle_deg, quality_warnings)
    """
    warnings: list[str] = []
    h, w = image_rgb.shape[:2]

    # 1. Upscale low-resolution images so small invoice text is readable
    working = image_rgb.copy()
    if w < 1100:
        scale = min(2.5, 1400.0 / max(w, 1))
        working = cv2.resize(
            working,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        if w < 650:
            warnings.append(f"Low-resolution source image ({w}x{h}); upscaled for OCR.")

    gray = cv2.cvtColor(working, cv2.COLOR_RGB2GRAY)
    blur_score = estimate_blur_score(gray)
    if blur_score < 65.0:
        warnings.append(f"Image appears blurry or low-contrast (sharpness={blur_score:.1f}).")

    # 2. Deskew minor tilt angles (negate detected skew angle to straighten)
    skew_angle = estimate_skew_angle(gray)
    if abs(skew_angle) >= 0.4:
        working = rotate_image(working, -skew_angle)
        gray = cv2.cvtColor(working, cv2.COLOR_RGB2GRAY)

    # 3. Fast edge-preserving denoise (avoid multi-second CPU stall on large pages)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)

    # 4. Contrast-limited adaptive histogram equalization for uneven lighting/shadows
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 5. Gentle unsharp mask if image is slightly blurry
    if blur_score < 120.0:
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
        enhanced = cv2.addWeighted(enhanced, 1.45, gaussian, -0.45, 0)

    # Convert back to 3-channel BGR so all OCR backends (RapidOCR, Tesseract, EasyOCR) accept it uniformly
    preprocessed_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return preprocessed_bgr, blur_score, skew_angle, warnings


def process_document(
    file_path: Path,
    original_filename: str,
    preview_dir: Path,
    invoice_id: str,
    dpi: Optional[int] = None,
) -> ProcessedDocument:
    """Load a PDF or image file, render pages, save UI previews, and preprocess for OCR."""
    dpi = dpi or settings.ocr_dpi
    ext = file_path.suffix.lower()
    preview_dir.mkdir(parents=True, exist_ok=True)
    pages: list[ProcessedPage] = []
    doc_warnings: list[str] = []

    if ext == ".pdf":
        try:
            pdf = fitz.open(str(file_path))
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to open PDF '{original_filename}': {exc}") from exc

        try:
            if pdf.needs_pass:
                raise DocumentProcessingError(
                    f"PDF '{original_filename}' is password-protected and cannot be processed."
                )
            if len(pdf) == 0:
                raise DocumentProcessingError(f"PDF '{original_filename}' contains zero pages.")

            zoom = dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)

            for idx, page in enumerate(pdf, start=1):
                native_text = (page.get_text("text") or "").strip()
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()

                preview_path = preview_dir / f"{invoice_id}_page_{idx}.png"
                Image.fromarray(img_rgb).save(preview_path, format="PNG")

                is_scanned = len(re.sub(r"\s+", "", native_text)) < 40
                if is_scanned:
                    preprocessed, blur_score, skew_angle, page_warnings = preprocess_image_for_ocr(img_rgb)
                else:
                    # Digital PDF already has crisp text layer; skip heavy OpenCV enhancement
                    preprocessed = img_rgb[:, :, ::-1].copy()
                    blur_score, skew_angle, page_warnings = 500.0, 0.0, []

                pages.append(
                    ProcessedPage(
                        page_number=idx,
                        raw_image_rgb=img_rgb,
                        preprocessed_image=preprocessed,
                        preview_path=preview_path,
                        native_pdf_text=native_text,
                        is_scanned_estimate=is_scanned,
                        blur_score=blur_score,
                        skew_angle_deg=skew_angle,
                        quality_warnings=page_warnings,
                    )
                )
                doc_warnings.extend(page_warnings)

            return ProcessedDocument(
                source_filename=original_filename,
                stored_path=file_path,
                document_type="pdf",
                page_count=len(pages),
                pages=pages,
                warnings=list(dict.fromkeys(doc_warnings)),
            )
        finally:
            pdf.close()

    # Handle JPG / JPEG / PNG images
    try:
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img)
            rgb_img = img.convert("RGB")
            img_rgb = np.array(rgb_img)
    except (UnidentifiedImageError, OSError) as exc:
        raise DocumentProcessingError(
            f"Failed to decode image '{original_filename}': {exc}"
        ) from exc

    preview_path = preview_dir / f"{invoice_id}_page_1.png"
    Image.fromarray(img_rgb).save(preview_path, format="PNG")

    preprocessed, blur_score, skew_angle, page_warnings = preprocess_image_for_ocr(img_rgb)
    pages.append(
        ProcessedPage(
            page_number=1,
            raw_image_rgb=img_rgb,
            preprocessed_image=preprocessed,
            preview_path=preview_path,
            native_pdf_text="",
            is_scanned_estimate=True,
            blur_score=blur_score,
            skew_angle_deg=skew_angle,
            quality_warnings=page_warnings,
        )
    )
    return ProcessedDocument(
        source_filename=original_filename,
        stored_path=file_path,
        document_type="image",
        page_count=1,
        pages=pages,
        warnings=list(dict.fromkeys(page_warnings)),
    )
