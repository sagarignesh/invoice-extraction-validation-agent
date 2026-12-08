"""Modular OCR pipeline supporting RapidOCR (ONNX PaddleOCR), Tesseract, and EasyOCR."""

from __future__ import annotations

import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from backend.config import settings
from backend.document_processor import ProcessedDocument, ProcessedPage

logger = logging.getLogger(__name__)


class OCREngineError(Exception):
    """Raised when an OCR engine is unavailable or fails fatally."""


@dataclass
class OCRLine:
    """Single recognized text line or span with bounding box and confidence."""

    text: str
    confidence: float  # 0..100
    bbox: Optional[list[float]] = None  # [x1, y1, x2, y2]


@dataclass
class PageOCRResult:
    """OCR result for a single document page."""

    page_number: int
    text: str
    lines: list[OCRLine] = field(default_factory=list)
    average_confidence: float = 0.0
    engine_name: str = ""
    used_native_pdf_text: bool = False


@dataclass
class DocumentOCRResult:
    """Aggregated OCR output across all pages of a document."""

    engine_name: str
    pages: list[PageOCRResult]
    full_text: str
    average_confidence: float
    warnings: list[str] = field(default_factory=list)


def _group_boxes_into_lines(items: list[tuple[list[float], str, float]]) -> tuple[str, list[OCRLine]]:
    """
    Sort bounding-box OCR detections top-to-bottom and merge horizontally aligned boxes
    into coherent text lines so tables and multi-column headers remain structured.
    """
    if not items:
        return "", []

    # Estimate typical line height
    heights = [max(1.0, box[3] - box[1]) for box, _, _ in items]
    median_h = float(np.median(heights)) if heights else 16.0
    y_tolerance = max(8.0, median_h * 0.55)

    # Sort by vertical center first
    enriched = []
    for box, text, conf in items:
        y_center = (box[1] + box[3]) / 2.0
        enriched.append((y_center, box[0], box, text.strip(), conf))
    enriched.sort(key=lambda r: (r[0], r[1]))

    rows: list[list[tuple[float, list[float], str, float]]] = []
    current_row: list[tuple[float, list[float], str, float]] = []
    current_y: Optional[float] = None

    for y_c, x_min, box, text, conf in enriched:
        if not text:
            continue
        if current_y is None or abs(y_c - current_y) <= y_tolerance:
            current_row.append((x_min, box, text, conf))
            if current_y is None:
                current_y = y_c
            else:
                current_y = (current_y * (len(current_row) - 1) + y_c) / len(current_row)
        else:
            rows.append(current_row)
            current_row = [(x_min, box, text, conf)]
            current_y = y_c

    if current_row:
        rows.append(current_row)

    line_texts: list[str] = []
    ocr_lines: list[OCRLine] = []

    for row in rows:
        row.sort(key=lambda item: item[0])
        joined_parts: list[str] = []
        prev_x2: Optional[float] = None
        for _, box, text, _ in row:
            if prev_x2 is not None:
                gap = box[0] - prev_x2
                # Preserve visual column separation with two spaces for tabular alignment
                joined_parts.append("   " if gap > median_h * 1.4 else " ")
            joined_parts.append(text)
            prev_x2 = box[2]

        line_str = "".join(joined_parts).strip()
        if not line_str:
            continue
        avg_conf = float(np.mean([c for _, _, _, c in row]))
        x1 = min(b[0] for _, b, _, _ in row)
        y1 = min(b[1] for _, b, _, _ in row)
        x2 = max(b[2] for _, b, _, _ in row)
        y2 = max(b[3] for _, b, _, _ in row)
        line_texts.append(line_str)
        ocr_lines.append(OCRLine(text=line_str, confidence=round(avg_conf, 2), bbox=[x1, y1, x2, y2]))

    return "\n".join(line_texts), ocr_lines


class BaseOCREngine(ABC):
    """Abstract interface for modular OCR backends."""

    name: str = "BaseOCR"

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return True if this OCR backend is installed and ready to run."""

    @abstractmethod
    def extract_page(self, page: ProcessedPage) -> PageOCRResult:
        """Extract text and confidence metrics from a single preprocessed page."""


class TesseractOCREngine(BaseOCREngine):
    """Tesseract OCR backend via pytesseract."""

    name = "Tesseract"

    def __init__(self, lang: Optional[str] = None) -> None:
        import pytesseract

        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        self._pytesseract = pytesseract
        self._lang = lang or settings.ocr_language

    @classmethod
    def is_available(cls) -> bool:
        try:
            import pytesseract

            cmd = settings.tesseract_cmd or pytesseract.pytesseract.tesseract_cmd or "tesseract"
            if Path(cmd).exists() or shutil.which(str(cmd)):
                pytesseract.pytesseract.tesseract_cmd = str(cmd)
                _ = pytesseract.get_tesseract_version()
                return True
        except Exception:
            return False
        return False

    def extract_page(self, page: ProcessedPage) -> PageOCRResult:
        from pytesseract import Output

        # Run on preprocessed image first; fallback to raw if preprocessed fails
        img = page.preprocessed_image
        config = "--oem 3 --psm 6"
        data = self._pytesseract.image_to_data(img, lang=self._lang, config=config, output_type=Output.DICT)
        raw_text = self._pytesseract.image_to_string(img, lang=self._lang, config=config)

        # Group words into lines by (block_num, par_num, line_num)
        grouped: dict[tuple[int, int, int], list[tuple[str, float, list[float]]]] = {}
        confs: list[float] = []
        n = len(data.get("text", []))
        for i in range(n):
            word = (data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if not word or conf < 0:
                continue
            key = (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            )
            x, y, w, h = float(data["left"][i]), float(data["top"][i]), float(data["width"][i]), float(data["height"][i])
            grouped.setdefault(key, []).append((word, conf, [x, y, x + w, y + h]))
            confs.append(conf)

        lines: list[OCRLine] = []
        for words in grouped.values():
            line_text = " ".join(w[0] for w in words)
            line_conf = float(np.mean([w[1] for w in words]))
            x1 = min(w[2][0] for w in words)
            y1 = min(w[2][1] for w in words)
            x2 = max(w[2][2] for w in words)
            y2 = max(w[2][3] for w in words)
            lines.append(OCRLine(text=line_text, confidence=round(line_conf, 2), bbox=[x1, y1, x2, y2]))

        avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0
        text = raw_text.strip() or "\n".join(line.text for line in lines)
        return PageOCRResult(
            page_number=page.page_number,
            text=text,
            lines=lines,
            average_confidence=avg_conf,
            engine_name=self.name,
        )


class RapidOCREngine(BaseOCREngine):
    """PaddleOCR ONNX Runtime backend (local, fast, zero external binary dependencies)."""

    name = "RapidOCR (PaddleOCR-ONNX)"
    _instance = None

    def __init__(self) -> None:
        if RapidOCREngine._instance is None:
            try:
                from rapidocr import RapidOCR

                RapidOCREngine._instance = RapidOCR()
            except ImportError:
                from rapidocr_onnxruntime import RapidOCR

                RapidOCREngine._instance = RapidOCR()
        self._ocr = RapidOCREngine._instance

    @classmethod
    def is_available(cls) -> bool:
        try:
            import rapidocr  # noqa: F401

            return True
        except Exception:
            try:
                import rapidocr_onnxruntime  # noqa: F401

                return True
            except Exception:
                return False

    def _run_on_image(self, image: np.ndarray) -> tuple[str, list[OCRLine], float]:
        raw_out = self._ocr(image)
        if raw_out is None:
            return "", [], 0.0

        boxes_and_text: list[tuple[list[float], str, float]] = []
        confs: list[float] = []

        # RapidOCR >= 2.0 / 3.x returns a RapidOCROutput dataclass (.boxes, .txts, .scores)
        if hasattr(raw_out, "boxes") and hasattr(raw_out, "txts") and hasattr(raw_out, "scores"):
            boxes = raw_out.boxes
            txts = raw_out.txts
            scores = raw_out.scores
            if boxes is None or not txts or not scores:
                return "", [], 0.0
            for poly, text, score in zip(boxes, txts, scores):
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
                conf_pct = round(float(score) * 100.0, 2)
                boxes_and_text.append((bbox, str(text), conf_pct))
                confs.append(conf_pct)
        else:
            # Legacy rapidocr_onnxruntime returns (result_list, elapse)
            result = raw_out[0] if isinstance(raw_out, tuple) else raw_out
            if not result:
                return "", [], 0.0
            for entry in result:
                poly, text, score = entry[0], str(entry[1]), float(entry[2])
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
                conf_pct = round(score * 100.0, 2)
                boxes_and_text.append((bbox, text, conf_pct))
                confs.append(conf_pct)

        text_block, ocr_lines = _group_boxes_into_lines(boxes_and_text)
        avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0
        return text_block, ocr_lines, avg_conf

    def extract_page(self, page: ProcessedPage) -> PageOCRResult:
        text_pre, lines_pre, conf_pre = self._run_on_image(page.preprocessed_image)

        # If preprocessed image produced sparse text or low confidence, also check raw RGB image
        if len(text_pre) < 30 or conf_pre < 65.0:
            raw_bgr = page.raw_image_rgb[:, :, ::-1]
            text_raw, lines_raw, conf_raw = self._run_on_image(raw_bgr)
            if len(text_raw) > len(text_pre) * 1.2 or (len(text_raw) >= len(text_pre) and conf_raw > conf_pre):
                return PageOCRResult(
                    page_number=page.page_number,
                    text=text_raw,
                    lines=lines_raw,
                    average_confidence=conf_raw,
                    engine_name=self.name,
                )

        return PageOCRResult(
            page_number=page.page_number,
            text=text_pre,
            lines=lines_pre,
            average_confidence=conf_pre,
            engine_name=self.name,
        )


class EasyOCREngine(BaseOCREngine):
    """Optional EasyOCR backend if installed."""

    name = "EasyOCR"
    _reader = None

    def __init__(self) -> None:
        import easyocr

        if EasyOCREngine._reader is None:
            EasyOCREngine._reader = easyocr.Reader(["en"], gpu=False)
        self._reader = EasyOCREngine._reader

    @classmethod
    def is_available(cls) -> bool:
        try:
            import easyocr  # noqa: F401

            return True
        except Exception:
            return False

    def extract_page(self, page: ProcessedPage) -> PageOCRResult:
        results = self._reader.readtext(page.preprocessed_image)
        if not results:
            return PageOCRResult(
                page_number=page.page_number,
                text="",
                lines=[],
                average_confidence=0.0,
                engine_name=self.name,
            )

        boxes_and_text: list[tuple[list[float], str, float]] = []
        confs: list[float] = []
        for poly, text, score in results:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            conf_pct = round(float(score) * 100.0, 2)
            boxes_and_text.append((bbox, str(text), conf_pct))
            confs.append(conf_pct)

        text_block, ocr_lines = _group_boxes_into_lines(boxes_and_text)
        avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0
        return PageOCRResult(
            page_number=page.page_number,
            text=text_block,
            lines=ocr_lines,
            average_confidence=avg_conf,
            engine_name=self.name,
        )


def list_available_ocr_engines() -> dict[str, bool]:
    """Return availability status of each registered OCR backend."""
    return {
        "rapidocr": RapidOCREngine.is_available(),
        "tesseract": TesseractOCREngine.is_available(),
        "easyocr": EasyOCREngine.is_available(),
    }


def get_ocr_engine(engine_preference: Optional[str] = None) -> BaseOCREngine:
    """Factory that instantiates the requested or best available OCR engine."""
    pref = (engine_preference or settings.ocr_engine or "auto").lower().strip()

    if pref == "tesseract":
        if not TesseractOCREngine.is_available():
            raise OCREngineError(
                "Tesseract OCR is selected, but the Tesseract binary was not found. "
                "Install Tesseract or switch OCR_ENGINE to 'auto' or 'rapidocr'."
            )
        return TesseractOCREngine()

    if pref == "rapidocr":
        if not RapidOCREngine.is_available():
            raise OCREngineError("RapidOCR is not installed. Run: pip install rapidocr-onnxruntime")
        return RapidOCREngine()

    if pref == "easyocr":
        if not EasyOCREngine.is_available():
            raise OCREngineError("EasyOCR is not installed. Run: pip install easyocr")
        return EasyOCREngine()

    if pref == "auto":
        # Prefer RapidOCR if Tesseract binary isn't installed; prefer Tesseract if user explicitly installed it
        if TesseractOCREngine.is_available():
            return TesseractOCREngine()
        if RapidOCREngine.is_available():
            return RapidOCREngine()
        if EasyOCREngine.is_available():
            return EasyOCREngine()
        raise OCREngineError("No OCR engine is available. Install rapidocr-onnxruntime or Tesseract OCR.")

    raise OCREngineError(f"Unknown OCR engine '{pref}'.")


def run_ocr_on_document(
    document: ProcessedDocument,
    engine_preference: Optional[str] = None,
) -> DocumentOCRResult:
    """
    Execute OCR across all pages of a ProcessedDocument.
    For digital PDFs that already contain selectable text, OCR still runs on the rendered page
    and native text is preserved if OCR misses characters or as an accuracy aid.
    """
    engine = get_ocr_engine(engine_preference)
    page_results: list[PageOCRResult] = []
    warnings = list(document.warnings)

    for page in document.pages:
        native_clean = page.native_pdf_text.strip()
        if native_clean and not page.is_scanned_estimate:
            ocr_res = PageOCRResult(
                page_number=page.page_number,
                text=native_clean,
                lines=[OCRLine(text=ln.strip(), confidence=99.5) for ln in native_clean.splitlines() if ln.strip()],
                average_confidence=99.5,
                engine_name="PyMuPDF Text",
                used_native_pdf_text=True,
            )
            page_results.append(ocr_res)
            continue

        try:
            ocr_res = engine.extract_page(page)
        except Exception as exc:
            logger.exception("OCR failed on page %s of %s", page.page_number, document.source_filename)
            warnings.append(f"OCR failed on page {page.page_number}: {exc}")
            ocr_res = PageOCRResult(
                page_number=page.page_number,
                text="",
                lines=[],
                average_confidence=0.0,
                engine_name=engine.name,
            )

        if native_clean and len(ocr_res.text.strip()) < 25:
            ocr_res.text = native_clean
            ocr_res.used_native_pdf_text = True
            if ocr_res.average_confidence == 0.0:
                ocr_res.average_confidence = 99.0

        if not ocr_res.text.strip():
            warnings.append(f"No readable text extracted on page {page.page_number}.")

        page_results.append(ocr_res)

    combined_sections = [
        f"--- PAGE {p.page_number} ---\n{p.text}" for p in page_results if p.text.strip()
    ]
    full_text = "\n\n".join(combined_sections).strip()
    confs = [p.average_confidence for p in page_results if p.average_confidence > 0]
    avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0

    engine_label = engine.name
    if any(p.used_native_pdf_text for p in page_results):
        engine_label = f"{engine.name} + PyMuPDF Text"

    return DocumentOCRResult(
        engine_name=engine_label,
        pages=page_results,
        full_text=full_text,
        average_confidence=avg_conf,
        warnings=list(dict.fromkeys(warnings)),
    )
