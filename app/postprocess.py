"""Vietnamese OCR post-processing."""

from __future__ import annotations

import re
import unicodedata


def normalize_line(text: str) -> str:
    """Normalize one OCR line.

    Args:
        text: Raw OCR line.

    Returns:
        Cleaned OCR line.
    """
    if text is None:
        return ""

    normalized_text = str(text)
    normalized_text = unicodedata.normalize("NFC", normalized_text)

    # Normalize whitespace inside one line.
    normalized_text = " ".join(normalized_text.split())

    return normalized_text.strip()


def normalize_vi_text(text: str) -> str:
    """Normalize Vietnamese OCR text.

    Args:
        text: Raw multi-line OCR text.

    Returns:
        Cleaned Vietnamese OCR text.
    """
    if text is None:
        return ""

    normalized_text = str(text)
    normalized_text = unicodedata.normalize("NFC", normalized_text)

    cleaned_lines: list[str] = []

    for line in normalized_text.splitlines():
        clean_line = normalize_line(line)

        if clean_line:
            cleaned_lines.append(clean_line)

    return "\n".join(cleaned_lines).strip()


def is_heading_like(line: str) -> bool:
    """Heuristic to detect heading-like OCR lines.

    Args:
        line: OCR line.

    Returns:
        True if the line looks like a heading.
    """
    clean_line = normalize_line(line)

    if not clean_line:
        return False

    if len(clean_line) > 120:
        return False

    # Common Vietnamese document headings.
    heading_keywords = {
        "thông báo",
        "quyết định",
        "công văn",
        "tờ trình",
        "biên bản",
        "quy định",
        "hợp đồng",
        "phụ lục",
        "cộng hòa xã hội chủ nghĩa việt nam",
        "độc lập",
    }

    lower_line = clean_line.lower()

    if any(keyword in lower_line for keyword in heading_keywords):
        return True

    # Mostly uppercase text can be treated as heading.
    letters = [char for char in clean_line if char.isalpha()]

    if letters:
        uppercase_count = sum(1 for char in letters if char.isupper())
        uppercase_ratio = uppercase_count / len(letters)

        if uppercase_ratio >= 0.75 and len(clean_line) <= 100:
            return True

    return False


def should_join_with_previous(previous_line: str, current_line: str) -> bool:
    """Decide whether current line should continue previous paragraph.

    Args:
        previous_line: Previous normalized line.
        current_line: Current normalized line.

    Returns:
        True if current line should join previous line.
    """
    previous_line = normalize_line(previous_line)
    current_line = normalize_line(current_line)

    if not previous_line or not current_line:
        return False

    if is_heading_like(previous_line) or is_heading_like(current_line):
        return False

    # Do not join bullets/list items.
    if re.match(r"^[-+•*]\s+", current_line):
        return False

    if re.match(r"^\d+[\).]\s+", current_line):
        return False

    # If previous line already ends a sentence, keep paragraph break.
    if previous_line.endswith((".", ":", ";", "!", "?")):
        return False

    # Short previous lines are often labels/headings.
    if len(previous_line) < 25:
        return False

    return True


def lines_to_markdown(lines: list[str]) -> str:
    """Convert OCR lines to readable markdown.

    Args:
        lines: OCR text lines.

    Returns:
        Markdown text.
    """
    normalized_lines = [
        normalize_line(line)
        for line in lines
        if normalize_line(line)
    ]

    if not normalized_lines:
        return ""

    markdown_blocks: list[str] = []

    for line in normalized_lines:
        if not markdown_blocks:
            if is_heading_like(line):
                markdown_blocks.append(f"# {line}")
            else:
                markdown_blocks.append(line)
            continue

        previous_block = markdown_blocks[-1]

        if is_heading_like(line):
            markdown_blocks.append(f"# {line}")
            continue

        if should_join_with_previous(previous_block, line):
            markdown_blocks[-1] = f"{previous_block} {line}"
        else:
            markdown_blocks.append(line)

    return "\n\n".join(markdown_blocks).strip()