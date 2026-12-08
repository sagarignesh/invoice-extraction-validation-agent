"""Root ASGI entry point for the AI-Powered Invoice Extraction and Validation Agent."""

import uvicorn

from backend.api import app
from backend.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
    )
