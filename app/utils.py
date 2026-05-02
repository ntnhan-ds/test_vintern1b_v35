"""Utility helpers."""

from __future__ import annotations

from pathlib import Path

from fastapi import UploadFile

from .config import settings


SUPPORTED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "bmp",
    "tiff",
    "tif",
    "webp",
    "pdf",
}


def get_file_extension(file_name: str) -> str:
    """Get file extension without dot."""
    return Path(file_name).suffix.lower().lstrip(".")


def validate_upload_file(upload_file: UploadFile) -> None:
    """Validate uploaded image/PDF file."""
    if not upload_file.filename:
        raise ValueError("Filename is required.")

    extension = get_file_extension(upload_file.filename)

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")


async def read_upload_file(upload_file: UploadFile) -> tuple[bytes, str, str | None]:
    """Read uploaded image/PDF bytes."""
    validate_upload_file(upload_file)

    file_bytes = await upload_file.read()

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    max_bytes = settings.OCR_MAX_FILE_MB * 1024 * 1024

    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"File too large. Max size is {settings.OCR_MAX_FILE_MB}MB."
        )

    file_name = upload_file.filename or "document"
    content_type = upload_file.content_type

    await upload_file.seek(0)

    return file_bytes, file_name, content_type