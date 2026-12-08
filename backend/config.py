"""Application configuration management using environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # Upload limits & security
    max_file_size_mb: int = Field(default=20, ge=1, le=100)
    max_batch_files: int = Field(default=25, ge=1, le=100)
    allowed_extensions: tuple[str, ...] = (".pdf", ".jpg", ".jpeg", ".png")

    # Paths
    upload_dir: Path = Field(default=BASE_DIR / "uploads")
    output_dir: Path = Field(default=BASE_DIR / "outputs")
    sample_dir: Path = Field(default=BASE_DIR / "sample_invoices")
    frontend_dir: Path = Field(default=BASE_DIR / "frontend")

    # OCR Settings
    ocr_engine: Literal["auto", "rapidocr", "tesseract", "easyocr"] = Field(default="auto")
    tesseract_cmd: str = Field(default="")
    ocr_dpi: int = Field(default=250, ge=100, le=600)
    ocr_language: str = Field(default="eng")

    # LLM Settings
    llm_provider: Literal["ollama", "openai", "gemini", "rule_based"] = Field(default="ollama")
    llm_model: str = Field(default="qwen2.5:7b-instruct")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    gemini_api_key: str = Field(default="")
    llm_timeout_seconds: float = Field(default=45.0, ge=5.0, le=300.0)
    llm_fallback_to_rules: bool = Field(default=True)

    # Validation Settings
    rounding_tolerance: float = Field(default=0.05, ge=0.0, le=5.0)
    require_tax_id: bool = Field(default=False)
    allow_future_invoice_dates_days: int = Field(default=365, ge=0, le=3650)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def public_summary(self) -> dict:
        """Return non-sensitive configuration summary safe for API responses and logs."""
        return {
            "ocr_engine": self.ocr_engine,
            "ocr_dpi": self.ocr_dpi,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "ollama_base_url": self.ollama_base_url,
            "openai_configured": bool(self.openai_api_key.strip()),
            "gemini_configured": bool(self.gemini_api_key.strip()),
            "llm_fallback_to_rules": self.llm_fallback_to_rules,
            "rounding_tolerance": self.rounding_tolerance,
            "require_tax_id": self.require_tax_id,
            "max_file_size_mb": self.max_file_size_mb,
        }


settings = Settings()
settings.ensure_directories()

# Set pytesseract path automatically if configured or found in common Windows path
if not settings.tesseract_cmd:
    common_win_path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if common_win_path.exists():
        settings.tesseract_cmd = str(common_win_path)
    elif os.environ.get("TESSERACT_CMD"):
        settings.tesseract_cmd = os.environ["TESSERACT_CMD"]
