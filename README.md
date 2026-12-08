# AI-Powered Invoice Extraction and Validation Agent

A full-stack, locally runnable **Invoice Extraction & Validation Agent** built with **FastAPI, PyMuPDF, OpenCV, RapidOCR/Tesseract, configurable LLMs (Ollama, OpenAI, Gemini, or deterministic fallback), Pydantic, and Decimal financial auditing**.

## Features

- **Multi-Format Ingestion**: Accepts single or batch uploads of `.pdf` (digital, scanned, and multi-page), `.jpg`, `.jpeg`, and `.png` invoices with magic-byte validation and file size checks.
- **Image Preprocessing**: Automatic EXIF orientation handling, upscaling for low-resolution scans, skew-angle correction, denoising, CLAHE contrast enhancement, and sharpening for blurry images.
- **Modular OCR Pipeline**: Pluggable `BaseOCREngine` interface supporting:
  - **RapidOCR** (PaddleOCR models via ONNX Runtime — works out-of-the-box locally without external binaries)
  - **Tesseract OCR** (`pytesseract`)
  - **EasyOCR** (optional)
  - Hybrid PyMuPDF text-layer support for digital PDFs
- **LLM-Assisted Extraction + Prompt-Injection Defense**:
  - Configurable provider: **Ollama** (local), **OpenAI / OpenAI-compatible APIs**, **Google Gemini API**, or **Deterministic Rule-Based NLP** (`rule_based`).
  - Automatic prompt-injection detection and untrusted-text isolation (`<UNTRUSTED_INVOICE_OCR_TEXT>`).
  - Never fabricates missing values (`null` when absent) and preserves original values for traceability.
  - Graceful automatic fallback to deterministic layout/regex extraction if an external/local LLM server is unreachable.
- **Independent Decimal Validation Engine**:
  - Never trusts LLM math or OCR success alone.
  - Validates required fields, ISO/calendar dates, currency codes, negative/unrealistic amounts, line-item math (`quantity * unit_price`), subtotal reconciliation, tax calculation (`subtotal * tax_rate`, without assuming a universal tax rate), total calculation (`subtotal + tax + shipping - discount`), rounding tolerance vs genuine math errors, and vendor-aware duplicate detection across uploaded batches.
  - Produces canonical statuses: `PASS`, `WARNING`, `REVIEW REQUIRED`, `ERROR`.
- **Interactive Web Dashboard & Exports**:
  - Live KPI dashboard, drag-and-drop multi-file uploader, real-time NDJSON pipeline stage progress, side-by-side original page preview + color-coded extracted fields, detailed validation report, and downloadable **Structured JSON**, **Validation Report (.txt / .json)**, and **Batch CSV**.

---

## Project Architecture

```text
project/
├── app.py                        # Root Uvicorn entry point
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment configuration template
├── backend/
│   ├── api.py                    # FastAPI routes & real-time NDJSON streaming
│   ├── config.py                 # Pydantic settings (secrets via env vars)
│   ├── document_processor.py     # Validation, PDF rendering, OpenCV preprocessing
│   ├── ocr_engine.py             # Modular OCR backends (RapidOCR, Tesseract, EasyOCR)
│   ├── llm_service.py            # Ollama / OpenAI / Gemini clients + injection guard
│   ├── invoice_extractor.py      # LLM + deterministic layout/regex extraction
│   ├── validation_engine.py      # Independent Decimal auditing & duplicate checks
│   ├── json_generator.py         # Schema validation & JSON export
│   ├── report_generator.py       # Validation report & batch CSV generation
│   └── sample_generator.py       # Generator for 10+ realistic test invoices
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── schemas/
│   └── invoice_schema.py         # Pydantic StandardizedInvoice & ValidationReport schemas
├── tests/
│   ├── test_ocr.py
│   ├── test_extraction.py
│   ├── test_validation.py
│   └── test_integration.py
├── sample_invoices/              # Sample PDF/PNG/JPG test invoices
├── uploads/                      # Stored uploaded files
└── outputs/                      # Generated JSON, reports, and page previews
```

---

## Installation & Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. OCR Setup

- **RapidOCR (Recommended / Out-of-the-Box)**: Installed automatically via `requirements.txt` (`rapidocr` + `onnxruntime`). No separate binary installation required.
- **Tesseract OCR (Optional)**:
  - **Windows**: Download and install the UB Mannheim Tesseract installer to `C:\Program Files\Tesseract-OCR\tesseract.exe`.
  - **macOS**: `brew install tesseract`
  - **Ubuntu/Debian**: `sudo apt-get install tesseract-ocr`
  - Set `OCR_ENGINE=tesseract` (or keep `OCR_ENGINE=auto`) in `.env`.

### 3. LLM Configuration

Copy `.env.example` to `.env` and choose your preferred provider:

```powershell
Copy-Item .env.example .env
```

- **Local LLM via Ollama (Default)**:
  1. Install [Ollama](https://ollama.com/) and pull a model: `ollama pull qwen2.5:7b-instruct`
  2. Ensure Ollama is running (`http://127.0.0.1:11434`).
  3. Set `LLM_PROVIDER=ollama` and `LLM_MODEL=qwen2.5:7b-instruct` in `.env`.
- **OpenAI / OpenAI-Compatible API**:
  - Set `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini`, and `OPENAI_API_KEY=your_key`.
- **Google Gemini API**:
  - Set `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash`, and `GEMINI_API_KEY=your_key`.
- **Offline / Deterministic Mode**:
  - Set `LLM_PROVIDER=rule_based` (or leave `LLM_FALLBACK_TO_RULES=true` so it automatically falls back if Ollama/API keys are unavailable).

---

## Running Locally

### Generate Sample Invoices (Optional)

```powershell
python -m backend.sample_generator
```

### Start the Web Application

```powershell
uvicorn app:app --reload
```

Open your browser at:
**[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### Run Tests

```powershell
pytest -v
```
