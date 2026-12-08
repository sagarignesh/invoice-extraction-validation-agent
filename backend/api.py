"""FastAPI application routes and real-time invoice processing pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import settings
from backend.document_processor import (
    DocumentProcessingError,
    process_document,
    sanitize_filename,
    validate_file_upload,
)
from backend.invoice_extractor import extract_invoice_data
from backend.json_generator import generate_validated_json_payload, save_invoice_json
from backend.llm_service import LLMService
from backend.ocr_engine import OCREngineError, list_available_ocr_engines, run_ocr_on_document
from backend.report_generator import (
    format_report_text,
    generate_batch_csv,
    save_validation_report,
)
from backend.validation_engine import build_duplicate_index, validate_invoice
from schemas.invoice_schema import (
    InvoiceProcessResult,
    ProcessingStageEvent,
    StandardizedInvoice,
    ValidationStatus,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("invoice_agent.api")

PREVIEW_DIR = settings.output_dir / "previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# In-memory store keyed by invoice_id for the running local server session
INVOICE_STORE: dict[str, InvoiceProcessResult] = {}


class RuntimeConfigUpdate(BaseModel):
    """Non-secret runtime configuration overrides from UI settings."""

    ocr_engine: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    rounding_tolerance: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    require_tax_id: Optional[bool] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_stage(stage: str, status: str, message: str) -> ProcessingStageEvent:
    return ProcessingStageEvent(stage=stage, status=status, message=message, timestamp=_now_iso())


def _compute_dashboard_stats(results: list[InvoiceProcessResult]) -> dict[str, int]:
    total = len(results)
    valid = sum(1 for r in results if r.validation_report.overall_status == ValidationStatus.PASS)
    review = sum(
        1
        for r in results
        if r.validation_report.overall_status in {ValidationStatus.WARNING, ValidationStatus.REVIEW_REQUIRED}
    )
    invalid = sum(1 for r in results if r.validation_report.overall_status == ValidationStatus.ERROR)
    return {
        "total_processed": total,
        "valid_invoices": valid,
        "review_required": review,
        "invalid_invoices": invalid,
    }


def _save_upload_safely(filename: str, content: bytes, invoice_id: str) -> Path:
    validate_file_upload(filename, content)
    safe_name = sanitize_filename(filename)
    stored_path = settings.upload_dir / f"{invoice_id}_{safe_name}"
    stored_path.write_bytes(content)
    return stored_path


def _process_single_file_sync(
    invoice_id: str,
    original_filename: str,
    content: bytes,
    ocr_engine: Optional[str] = None,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> tuple[StandardizedInvoice, str, list[str], list[ProcessingStageEvent]]:
    """Run ingestion -> preprocessing -> OCR -> extraction for a single file."""
    stages: list[ProcessingStageEvent] = []
    safe_name = sanitize_filename(original_filename)

    stored_path = _save_upload_safely(original_filename, content, invoice_id)
    stages.append(_make_stage("Document uploaded", "completed", f"Validated and stored '{safe_name}'"))

    doc = process_document(
        file_path=stored_path,
        original_filename=safe_name,
        preview_dir=PREVIEW_DIR,
        invoice_id=invoice_id,
    )
    stages.append(
        _make_stage(
            "OCR processing",
            "completed",
            f"Prepared {doc.page_count} page(s) for OCR",
        )
    )

    ocr_result = run_ocr_on_document(doc, engine_preference=ocr_engine)
    stages.append(
        _make_stage(
            "Text extraction",
            "completed",
            f"Extracted {len(ocr_result.full_text)} chars via {ocr_result.engine_name} (avg conf {ocr_result.average_confidence:.1f}%)",
        )
    )

    standardized = extract_invoice_data(
        ocr_result=ocr_result,
        source_file=safe_name,
        llm_provider=llm_provider,
        llm_model=llm_model,
    )
    stages.append(
        _make_stage(
            "AI information extraction",
            "completed",
            f"Structured fields extracted via {standardized.extraction_metadata.extraction_method}",
        )
    )

    page_image_urls = [
        f"/api/previews/{p.preview_path.name}"
        for p in doc.pages
        if p.preview_path is not None
    ]
    return standardized, ocr_result.full_text, page_image_urls, stages


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AI-Powered Invoice Extraction & Validation Agent",
        version="1.0.0",
        description="Modular OCR, LLM-assisted extraction, and independent financial validation.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings.frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(settings.frontend_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = settings.frontend_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        llm_status = LLMService().check_availability()
        return {
            "status": "ok",
            "ocr_engines": list_available_ocr_engines(),
            "llm_status": llm_status,
            "config": settings.public_summary(),
        }

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "config": settings.public_summary(),
            "ocr_engines": list_available_ocr_engines(),
            "llm_status": LLMService().check_availability(),
        }

    @app.post("/api/config")
    def update_config(payload: RuntimeConfigUpdate) -> dict[str, Any]:
        if payload.ocr_engine in {"auto", "rapidocr", "tesseract", "easyocr"}:
            settings.ocr_engine = payload.ocr_engine  # type: ignore[assignment]
        if payload.llm_provider in {"ollama", "openai", "gemini", "rule_based"}:
            settings.llm_provider = payload.llm_provider  # type: ignore[assignment]
        if payload.llm_model is not None and payload.llm_model.strip():
            settings.llm_model = payload.llm_model.strip()
        if payload.rounding_tolerance is not None:
            settings.rounding_tolerance = payload.rounding_tolerance
        if payload.require_tax_id is not None:
            settings.require_tax_id = payload.require_tax_id
        return {
            "status": "updated",
            "config": settings.public_summary(),
            "llm_status": LLMService().check_availability(),
        }

    @app.get("/api/invoices")
    def list_invoices() -> dict[str, Any]:
        results = list(INVOICE_STORE.values())
        return {
            "dashboard": _compute_dashboard_stats(results),
            "invoices": [r.model_dump(mode="json") for r in results],
        }

    @app.delete("/api/invoices")
    def clear_invoices() -> dict[str, str]:
        INVOICE_STORE.clear()
        return {"status": "cleared"}

    @app.get("/api/invoices/export/csv")
    def export_batch_csv(ids: Optional[str] = Query(default=None)) -> Response:
        if ids:
            requested = [i.strip() for i in ids.split(",") if i.strip()]
            items = [INVOICE_STORE[i] for i in requested if i in INVOICE_STORE]
        else:
            items = list(INVOICE_STORE.values())

        if not items:
            raise HTTPException(status_code=404, detail="No processed invoices available to export.")

        csv_text = generate_batch_csv(items)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="invoices_validation_summary.csv"'},
        )

    @app.get("/api/invoices/{invoice_id}")
    def get_invoice_detail(invoice_id: str) -> dict[str, Any]:
        if invoice_id not in INVOICE_STORE:
            raise HTTPException(status_code=404, detail="Invoice not found.")
        return INVOICE_STORE[invoice_id].model_dump(mode="json")

    @app.get("/api/invoices/{invoice_id}/download/json")
    def download_invoice_json(invoice_id: str) -> JSONResponse:
        if invoice_id not in INVOICE_STORE:
            raise HTTPException(status_code=404, detail="Invoice not found.")
        item = INVOICE_STORE[invoice_id]
        payload = generate_validated_json_payload(item.standardized_invoice, include_traceability=True)
        fname = sanitize_filename(Path(item.standardized_invoice.extraction_metadata.source_file).stem)
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": f'attachment; filename="{fname}_extracted.json"'},
        )

    @app.get("/api/invoices/{invoice_id}/download/report")
    def download_validation_report(
        invoice_id: str,
        format: str = Query(default="txt", pattern="^(txt|json)$"),
    ) -> Response:
        if invoice_id not in INVOICE_STORE:
            raise HTTPException(status_code=404, detail="Invoice not found.")
        item = INVOICE_STORE[invoice_id]
        fname = sanitize_filename(Path(item.standardized_invoice.extraction_metadata.source_file).stem)
        if format == "json":
            return JSONResponse(
                content=item.validation_report.model_dump(mode="json"),
                headers={"Content-Disposition": f'attachment; filename="{fname}_validation_report.json"'},
            )
        txt = format_report_text(item.validation_report)
        return Response(
            content=txt,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}_validation_report.txt"'},
        )

    @app.get("/api/previews/{filename}")
    def get_preview_image(filename: str) -> FileResponse:
        safe = sanitize_filename(filename)
        path = PREVIEW_DIR / safe
        if not path.exists() or path.parent.resolve() != PREVIEW_DIR.resolve():
            raise HTTPException(status_code=404, detail="Preview image not found.")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/invoices/process")
    async def process_invoices_batch(
        files: list[UploadFile] = File(...),
        ocr_engine: Optional[str] = Form(default=None),
        llm_provider: Optional[str] = Form(default=None),
        llm_model: Optional[str] = Form(default=None),
        rounding_tolerance: Optional[float] = Form(default=None),
        require_tax_id: Optional[bool] = Form(default=None),
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No invoice files uploaded.")
        if len(files) > settings.max_batch_files:
            raise HTTPException(
                status_code=400,
                detail=f"Batch exceeds maximum of {settings.max_batch_files} files.",
            )

        extracted_batch: list[tuple[str, StandardizedInvoice, str, list[str], list[ProcessingStageEvent]]] = []
        errors: list[dict[str, str]] = []

        for upload in files:
            inv_id = uuid.uuid4().hex[:12]
            orig_name = upload.filename or f"invoice_{inv_id}"
            try:
                content = await upload.read()
                std_inv, ocr_text, page_urls, stages = await asyncio.to_thread(
                    _process_single_file_sync,
                    inv_id,
                    orig_name,
                    content,
                    ocr_engine,
                    llm_provider,
                    llm_model,
                )
                extracted_batch.append((inv_id, std_inv, ocr_text, page_urls, stages))
                logger.info("Extracted invoice %s (%s)", inv_id, sanitize_filename(orig_name))
            except (DocumentProcessingError, OCREngineError) as exc:
                logger.warning("Processing error for %s: %s", sanitize_filename(orig_name), exc)
                errors.append({"file": sanitize_filename(orig_name), "error": str(exc)})
            except Exception as exc:
                logger.exception("Unexpected error processing %s", sanitize_filename(orig_name))
                errors.append({"file": sanitize_filename(orig_name), "error": f"Internal processing error: {exc}"})

        # Build batch duplicate lookup index across all successfully extracted invoices in this upload batch
        dup_index = build_duplicate_index([(eid, inv) for eid, inv, _, _, _ in extracted_batch])

        batch_results: list[InvoiceProcessResult] = []
        for inv_id, std_inv, ocr_text, page_urls, stages in extracted_batch:
            report = validate_invoice(
                invoice=std_inv,
                invoice_id=inv_id,
                rounding_tolerance=rounding_tolerance,
                require_tax_id=require_tax_id,
                duplicate_context=dup_index,
            )
            stages.append(
                _make_stage(
                    "Validation",
                    "completed",
                    f"Completed {report.fields_checked} checks -> {report.overall_status.value}",
                )
            )
            save_invoice_json(std_inv, settings.output_dir, inv_id)
            save_validation_report(report, settings.output_dir, inv_id)
            stages.append(
                _make_stage(
                    "Results generated",
                    "completed",
                    "Saved structured JSON and validation report",
                )
            )

            res = InvoiceProcessResult(
                invoice_id=inv_id,
                standardized_invoice=std_inv,
                validation_report=report,
                ocr_text_preview=ocr_text[:4000],
                page_images=page_urls,
                stages=stages,
                json_download_url=f"/api/invoices/{inv_id}/download/json",
                report_download_url=f"/api/invoices/{inv_id}/download/report",
            )
            INVOICE_STORE[inv_id] = res
            batch_results.append(res)

        all_results = list(INVOICE_STORE.values())
        return {
            "processed_count": len(batch_results),
            "error_count": len(errors),
            "errors": errors,
            "dashboard": _compute_dashboard_stats(all_results),
            "results": [r.model_dump(mode="json") for r in batch_results],
        }

    @app.post("/api/invoices/process-stream")
    async def process_invoices_stream(
        files: list[UploadFile] = File(...),
        ocr_engine: Optional[str] = Form(default=None),
        llm_provider: Optional[str] = Form(default=None),
        llm_model: Optional[str] = Form(default=None),
        rounding_tolerance: Optional[float] = Form(default=None),
        require_tax_id: Optional[bool] = Form(default=None),
    ) -> StreamingResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No invoice files uploaded.")
        if len(files) > settings.max_batch_files:
            raise HTTPException(
                status_code=400,
                detail=f"Batch exceeds maximum of {settings.max_batch_files} files.",
            )

        # Read file bytes upfront before returning StreamingResponse (UploadFile closes after handler returns)
        buffered_files: list[tuple[str, str, bytes]] = []
        for upload in files:
            inv_id = uuid.uuid4().hex[:12]
            orig_name = upload.filename or f"invoice_{inv_id}"
            content = await upload.read()
            buffered_files.append((inv_id, orig_name, content))

        async def event_stream() -> AsyncGenerator[str, None]:
            def emit(event_type: str, payload: dict[str, Any]) -> str:
                return json.dumps({"event": event_type, **payload}, ensure_ascii=False) + "\n"

            extracted_batch: list[tuple[str, StandardizedInvoice, str, list[str], list[ProcessingStageEvent]]] = []
            errors: list[dict[str, str]] = []

            for inv_id, orig_name, content in buffered_files:
                safe_name = sanitize_filename(orig_name)
                stages: list[ProcessingStageEvent] = []
                try:
                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": "Document uploaded", "status": "in_progress", "message": f"Uploading and validating '{safe_name}'"})
                    stored_path = _save_upload_safely(orig_name, content, inv_id)
                    st1 = _make_stage("Document uploaded", "completed", f"Validated '{safe_name}'")
                    stages.append(st1)
                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": st1.stage, "status": "completed", "message": st1.message})

                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": "OCR processing", "status": "in_progress", "message": "Rendering pages and preprocessing images"})
                    doc = await asyncio.to_thread(
                        process_document,
                        stored_path,
                        safe_name,
                        PREVIEW_DIR,
                        inv_id,
                    )
                    st2 = _make_stage("OCR processing", "completed", f"Preprocessed {doc.page_count} page(s)")
                    stages.append(st2)
                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": st2.stage, "status": "completed", "message": st2.message})

                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": "Text extraction", "status": "in_progress", "message": "Running OCR engine on pages"})
                    ocr_result = await asyncio.to_thread(run_ocr_on_document, doc, ocr_engine)
                    st3 = _make_stage("Text extraction", "completed", f"{ocr_result.engine_name} ({ocr_result.average_confidence:.1f}% conf)")
                    stages.append(st3)
                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": st3.stage, "status": "completed", "message": st3.message})

                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": "AI information extraction", "status": "in_progress", "message": "Interpreting invoice structure"})
                    standardized = await asyncio.to_thread(
                        extract_invoice_data,
                        ocr_result,
                        safe_name,
                        llm_provider,
                        llm_model,
                    )
                    st4 = _make_stage("AI information extraction", "completed", f"Method: {standardized.extraction_metadata.extraction_method}")
                    stages.append(st4)
                    yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": st4.stage, "status": "completed", "message": st4.message})

                    page_urls = [
                        f"/api/previews/{p.preview_path.name}"
                        for p in doc.pages
                        if p.preview_path is not None
                    ]
                    extracted_batch.append((inv_id, standardized, ocr_result.full_text, page_urls, stages))
                except (DocumentProcessingError, OCREngineError) as exc:
                    errors.append({"file": safe_name, "error": str(exc)})
                    yield emit("file_error", {"invoice_id": inv_id, "file": safe_name, "error": str(exc)})
                except Exception as exc:
                    logger.exception("Stream error processing %s", safe_name)
                    errors.append({"file": safe_name, "error": str(exc)})
                    yield emit("file_error", {"invoice_id": inv_id, "file": safe_name, "error": str(exc)})

            dup_index = build_duplicate_index([(eid, inv) for eid, inv, _, _, _ in extracted_batch])
            batch_results: list[InvoiceProcessResult] = []

            for inv_id, std_inv, ocr_text, page_urls, stages in extracted_batch:
                safe_name = std_inv.extraction_metadata.source_file
                yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": "Validation", "status": "in_progress", "message": "Running Decimal financial & batch checks"})
                report = validate_invoice(
                    invoice=std_inv,
                    invoice_id=inv_id,
                    rounding_tolerance=rounding_tolerance,
                    require_tax_id=require_tax_id,
                    duplicate_context=dup_index,
                )
                st5 = _make_stage("Validation", "completed", f"{report.overall_status.value} ({report.fields_checked} checks)")
                stages.append(st5)
                yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": st5.stage, "status": "completed", "message": st5.message})

                save_invoice_json(std_inv, settings.output_dir, inv_id)
                save_validation_report(report, settings.output_dir, inv_id)
                st6 = _make_stage("Results generated", "completed", "JSON and validation report ready")
                stages.append(st6)
                yield emit("stage", {"invoice_id": inv_id, "file": safe_name, "stage": st6.stage, "status": "completed", "message": st6.message})

                res = InvoiceProcessResult(
                    invoice_id=inv_id,
                    standardized_invoice=std_inv,
                    validation_report=report,
                    ocr_text_preview=ocr_text[:4000],
                    page_images=page_urls,
                    stages=stages,
                    json_download_url=f"/api/invoices/{inv_id}/download/json",
                    report_download_url=f"/api/invoices/{inv_id}/download/report",
                )
                INVOICE_STORE[inv_id] = res
                batch_results.append(res)

            all_results = list(INVOICE_STORE.values())
            yield emit(
                "complete",
                {
                    "processed_count": len(batch_results),
                    "error_count": len(errors),
                    "errors": errors,
                    "dashboard": _compute_dashboard_stats(all_results),
                    "results": [r.model_dump(mode="json") for r in batch_results],
                },
            )

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        if not settings.sample_dir.exists():
            return {"samples": []}
        samples = [
            {"name": p.name, "size_bytes": p.stat().st_size}
            for p in sorted(settings.sample_dir.iterdir())
            if p.is_file() and p.suffix.lower() in settings.allowed_extensions
        ]
        return {"samples": samples}

    @app.post("/api/samples/run")
    async def run_sample_invoices(
        names: Optional[list[str]] = Query(default=None),
        ocr_engine: Optional[str] = Query(default=None),
        llm_provider: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        if not settings.sample_dir.exists():
            raise HTTPException(status_code=404, detail="Sample invoices directory does not exist.")
        candidates = [
            p
            for p in sorted(settings.sample_dir.iterdir())
            if p.is_file()
            and p.suffix.lower() in settings.allowed_extensions
            and (not names or p.name in names)
        ]
        if not candidates:
            raise HTTPException(status_code=404, detail="No matching sample invoices found.")

        extracted_batch: list[tuple[str, StandardizedInvoice, str, list[str], list[ProcessingStageEvent]]] = []
        for p in candidates:
            inv_id = uuid.uuid4().hex[:12]
            std_inv, ocr_text, page_urls, stages = await asyncio.to_thread(
                _process_single_file_sync,
                inv_id,
                p.name,
                p.read_bytes(),
                ocr_engine,
                llm_provider,
                None,
            )
            extracted_batch.append((inv_id, std_inv, ocr_text, page_urls, stages))

        dup_index = build_duplicate_index([(eid, inv) for eid, inv, _, _, _ in extracted_batch])
        batch_results: list[InvoiceProcessResult] = []
        for inv_id, std_inv, ocr_text, page_urls, stages in extracted_batch:
            report = validate_invoice(invoice=std_inv, invoice_id=inv_id, duplicate_context=dup_index)
            stages.append(_make_stage("Validation", "completed", f"Status: {report.overall_status.value}"))
            save_invoice_json(std_inv, settings.output_dir, inv_id)
            save_validation_report(report, settings.output_dir, inv_id)
            stages.append(_make_stage("Results generated", "completed", "Outputs saved"))
            res = InvoiceProcessResult(
                invoice_id=inv_id,
                standardized_invoice=std_inv,
                validation_report=report,
                ocr_text_preview=ocr_text[:4000],
                page_images=page_urls,
                stages=stages,
                json_download_url=f"/api/invoices/{inv_id}/download/json",
                report_download_url=f"/api/invoices/{inv_id}/download/report",
            )
            INVOICE_STORE[inv_id] = res
            batch_results.append(res)

        all_results = list(INVOICE_STORE.values())
        return {
            "processed_count": len(batch_results),
            "dashboard": _compute_dashboard_stats(all_results),
            "results": [r.model_dump(mode="json") for r in batch_results],
        }

    return app


app = create_app()
