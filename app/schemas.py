"""API schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class OCRMarkdownResponse(BaseModel):
    """OCR markdown response."""

    file_name: str
    markdown: str
    execution_time_seconds: float | None = None
    status: str = "success"
    model_trace: dict[str, Any] = Field(default_factory=dict)