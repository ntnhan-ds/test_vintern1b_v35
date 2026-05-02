"""OCR Markdown API."""

from __future__ import annotations

import asyncio

from fastapi import FastAPI, File, HTTPException, UploadFile

from .model_manager import model_manager
from .pipeline import document_to_markdown
from .schemas import OCRMarkdownResponse
from .utils import read_upload_file


app = FastAPI(
    title="Vintern OCR Markdown Service",
    version="2.1.0",
)


@app.on_event("startup")
async def startup() -> None:
    """Load model once when service starts."""
    await asyncio.to_thread(model_manager.warmup)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


@app.post(
    "/v1/ocr/markdown",
    response_model=OCRMarkdownResponse,
)
async def extract_markdown(
    file: UploadFile = File(...),
) -> OCRMarkdownResponse:
    """Extract markdown from uploaded image or PDF."""
    try:
        file_bytes, file_name, content_type = await read_upload_file(file)

        markdown, _line_dicts, model_trace = await asyncio.to_thread(
            document_to_markdown,
            file_bytes,
            file_name,
            content_type,
        )

        execution_time_seconds = model_trace.get("total_elapsed_seconds")

        return OCRMarkdownResponse(
            file_name=file_name,
            markdown=markdown,
            execution_time_seconds=execution_time_seconds,
            status="success",
            model_trace=model_trace,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "VALIDATION_ERROR",
                "error_message": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "error_code": "INTERNAL_ERROR",
                "error_message": str(exc),
            },
        ) from exc