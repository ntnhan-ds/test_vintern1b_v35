"""Official Vintern image/PDF to Markdown pipeline."""

from __future__ import annotations

import re
import time
from io import BytesIO
from typing import Any

import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from torchvision.transforms.functional import InterpolationMode

from .config import settings
from .model_manager import model_manager


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# Keep the prompt short and strict.
# Vintern is a small VLM; long instruction prompts make it "rewrite" or hallucinate.
VINTERN_OCR_PROMPT = """<image>
Trích xuất nguyên văn toàn bộ chữ nhìn thấy trong ảnh.

Yêu cầu:
- Chỉ ghi nội dung có trong ảnh.
- Không suy đoán, không thêm thông tin ngoài ảnh.
- Không tóm tắt, không diễn giải.
- Giữ tiếng Việt có dấu.
- Giữ thứ tự đọc từ trên xuống dưới, trái sang phải.
- Giữ các dòng, mục đánh số và gạch đầu dòng gần giống tài liệu gốc.
- Không tự tạo bảng nếu ảnh không có bảng.
- Nếu phần nào không đọc rõ, ghi [không rõ].

Trả về Markdown thuần:
"""


def build_transform(input_size: int) -> T.Compose:
    """Build Vintern image transform.

    Do not do OCR-style enhancement here.
    Vintern expects normal InternVL-style RGB resize + ImageNet normalize.
    """
    return T.Compose(
        [
            T.Lambda(
                lambda img: img.convert("RGB")
                if img.mode != "RGB"
                else img
            ),
            T.Resize(
                (input_size, input_size),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    """Find closest patch aspect ratio for dynamic preprocessing."""
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height

    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)

        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            ratio_area = image_size * image_size * ratio[0] * ratio[1]
            if area > 0.5 * ratio_area:
                best_ratio = ratio

    return best_ratio


def dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 12,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> list[Image.Image]:
    """Split page image into dynamic 448px patches for Vintern.

    This does not enhance or degrade the image. It only:
    - fixes EXIF orientation,
    - converts to RGB,
    - resizes into model patches.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")

    orig_width, orig_height = image.size
    aspect_ratio = orig_width / max(orig_height, 1)

    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda item: item[0] * item[1],
    )

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio=aspect_ratio,
        target_ratios=target_ratios,
        width=orig_width,
        height=orig_height,
        image_size=image_size,
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize(
        (target_width, target_height),
        Image.Resampling.BICUBIC,
    )

    processed_images: list[Image.Image] = []
    cols = target_width // image_size

    for index in range(blocks):
        box = (
            (index % cols) * image_size,
            (index // cols) * image_size,
            ((index % cols) + 1) * image_size,
            ((index // cols) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    # Thumbnail gives the model global layout context.
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(
            image.resize(
                (image_size, image_size),
                Image.Resampling.BICUBIC,
            )
        )

    return processed_images


def image_to_pixel_values(
    image: Image.Image,
    input_size: int,
    max_num: int,
    torch_dtype: torch.dtype,
    device: str,
) -> torch.Tensor:
    """Convert PIL image to Vintern pixel values."""
    transform = build_transform(input_size=input_size)

    images = dynamic_preprocess(
        image=image,
        image_size=input_size,
        max_num=max_num,
        use_thumbnail=True,
    )

    pixel_values = [transform(item) for item in images]
    pixel_values_tensor = torch.stack(pixel_values).to(torch_dtype)

    if device == "cuda":
        pixel_values_tensor = pixel_values_tensor.cuda()

    return pixel_values_tensor


def clean_markdown(raw_text: str) -> str:
    """Clean Vintern response into markdown text."""
    text = str(raw_text or "").strip()

    # Remove markdown fences if model adds them.
    text = re.sub(r"^```(?:markdown|md)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    # Remove common assistant-like prefixes.
    bad_prefixes = [
        "Markdown:",
        "Kết quả:",
        "Nội dung:",
        "OCR:",
        "Trả về Markdown thuần:",
    ]

    for prefix in bad_prefixes:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()

    lines = [line.rstrip() for line in text.splitlines()]

    cleaned_lines: list[str] = []
    previous_blank = False

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
            continue

        cleaned_lines.append(line)
        previous_blank = False

    return "\n".join(cleaned_lines).strip()


def markdown_to_line_dicts(
    markdown: str,
    page_index: int,
) -> list[dict[str, Any]]:
    """Create line objects compatible with the existing API schema."""
    lines: list[dict[str, Any]] = []

    for line in markdown.splitlines():
        clean_line = line.strip()
        if not clean_line:
            continue

        lines.append(
            {
                "page_index": page_index,
                "text": clean_line,
                "confidence": None,
                "box": None,
                "paddle_text": None,
                "vietocr_text": None,
                "debug_crop_path": None,
            }
        )

    return lines


def build_generation_config() -> dict[str, Any]:
    """Build conservative generation config for OCR.

    For OCR, avoid sampling and avoid high repetition penalty.
    High repetition penalty often makes the model avoid repeated document words
    and hallucinate alternatives.
    """
    return {
        "max_new_tokens": settings.VINTERN_MAX_NEW_TOKENS,
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
    }


def run_vintern_on_image(
    image: Image.Image,
    page_index: int,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Run Vintern on one image/page."""
    model, tokenizer, device, torch_dtype = model_manager.get_vintern()

    started_at = time.perf_counter()

    pixel_values = image_to_pixel_values(
        image=image,
        input_size=settings.VINTERN_IMAGE_SIZE,
        max_num=settings.VINTERN_MAX_PATCHES,
        torch_dtype=torch_dtype,
        device=device,
    )

    generation_config = build_generation_config()

    with torch.inference_mode():
        chat_result = model.chat(
            tokenizer,
            pixel_values,
            VINTERN_OCR_PROMPT,
            generation_config,
            history=None,
            return_history=True,
        )

    if isinstance(chat_result, tuple):
        response = chat_result[0]
    else:
        response = chat_result

    elapsed_seconds = time.perf_counter() - started_at

    markdown = clean_markdown(str(response))
    line_dicts = markdown_to_line_dicts(
        markdown=markdown,
        page_index=page_index,
    )

    stats = {
        "page_index": page_index,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "patch_count": int(pixel_values.shape[0]),
        "device": device,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "output_chars": len(markdown),
    }

    return markdown, line_dicts, stats


def render_pdf_pages(file_bytes: bytes) -> list[Image.Image]:
    """Render PDF pages to PIL images.

    Vintern reads images, not raw PDF bytes.
    This supports both scanned and non-scanned PDFs by rendering pages first.
    """
    import fitz

    document = fitz.open(stream=file_bytes, filetype="pdf")

    try:
        page_count = min(len(document), settings.PDF_MAX_PAGES)
        images: list[Image.Image] = []

        zoom = settings.PDF_DPI / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        for page_index in range(page_count):
            page = document.load_page(page_index)
            pixmap = page.get_pixmap(
                matrix=matrix,
                alpha=False,
            )

            image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")
            images.append(image)

        return images

    finally:
        document.close()


def load_document_pages(
    file_bytes: bytes,
    file_name: str,
    content_type: str | None,
) -> tuple[list[Image.Image], str]:
    """Load uploaded image/PDF into page images."""
    lower_name = file_name.lower()
    content_type = content_type or ""

    if lower_name.endswith(".pdf") or content_type == "application/pdf":
        return render_pdf_pages(file_bytes), "pdf"

    image = Image.open(BytesIO(file_bytes)).convert("RGB")
    image = ImageOps.exif_transpose(image).convert("RGB")
    return [image], "image"


def document_to_markdown(
    file_bytes: bytes,
    file_name: str,
    content_type: str | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Run Vintern OCR/VLM pipeline for image or PDF."""
    started_at = time.perf_counter()

    pages, input_type = load_document_pages(
        file_bytes=file_bytes,
        file_name=file_name,
        content_type=content_type,
    )

    if not pages:
        raise ValueError("No pages found in uploaded document.")

    all_markdown_blocks: list[str] = []
    all_lines: list[dict[str, Any]] = []
    page_stats: list[dict[str, Any]] = []

    for page_index, image in enumerate(pages, start=1):
        markdown, line_dicts, stats = run_vintern_on_image(
            image=image,
            page_index=page_index,
        )

        if len(pages) > 1:
            all_markdown_blocks.append(f"## Trang {page_index}\n\n{markdown}")
        else:
            all_markdown_blocks.append(markdown)

        all_lines.extend(line_dicts)
        page_stats.append(stats)

    elapsed_seconds = time.perf_counter() - started_at

    markdown = "\n\n".join(
        block.strip()
        for block in all_markdown_blocks
        if block.strip()
    ).strip()

    model_trace = {
        "engine": "vintern",
        "model": settings.VINTERN_MODEL_ID,
        "layout": "Vintern full-page visual document understanding",
        "ocr": "Official 5CD-AI/Vintern-1B-v3_5 Transformers model",
        "recognizer": "Vintern model.chat full image/page",
        "input_type": input_type,
        "page_count": len(pages),
        "pdf_dpi": settings.PDF_DPI if input_type == "pdf" else None,
        "max_patches": settings.VINTERN_MAX_PATCHES,
        "max_new_tokens": settings.VINTERN_MAX_NEW_TOKENS,
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
        },
        "total_elapsed_seconds": round(elapsed_seconds, 3),
        "page_stats": page_stats,
    }

    return markdown, all_lines, model_trace