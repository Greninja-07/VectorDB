"""Document extraction and token-aware overlapping passages."""
from io import BytesIO
from pathlib import Path
import re
import unicodedata

from pypdf import PdfReader

MAX_BYTES = 8 * 1024 * 1024
MAX_CHARS = 500_000
MAX_PAGES = 200


def extract(name: str, data: bytes) -> list[str]:
    suffix = Path(name).suffix.lower()
    if len(data) > MAX_BYTES:
        raise ValueError("File exceeds 8 MiB")
    if suffix in {".txt", ".md", ".markdown"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Use UTF-8 text") from exc
        if "\x00" in text:
            raise ValueError("Binary data in text file")
        pages = [text]
    elif suffix == ".pdf":
        try:
            pdf = PdfReader(BytesIO(data))
            if pdf.is_encrypted:
                raise ValueError("Encrypted PDFs are unsupported")
            if len(pdf.pages) > MAX_PAGES:
                raise ValueError("PDF exceeds 200 pages")
            pages = [page.extract_text() or "" for page in pdf.pages]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Cannot read this PDF") from exc
    else:
        raise ValueError("Choose a .txt, .md, .markdown or .pdf file")
    pages = [unicodedata.normalize("NFC", page).strip() for page in pages]
    if sum(map(len, pages)) > MAX_CHARS:
        raise ValueError("Document exceeds 500,000 characters")
    if not any(pages):
        raise ValueError("No selectable text found. Scanned PDFs require OCR first.")
    return pages


def passages(pages, tokenizer):
    """Keep page numbers and character offsets for exact source highlighting."""
    for page, text in enumerate(pages, 1):
        if not text:
            continue
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            truncation=False, verbose=False)["offset_mapping"]
        # For short notes, use paragraphs rather than burying a match in a whole page.
        breaks = list(re.finditer(r"\n[ \t]*\n", text)) if len(offsets) <= 200 else []
        if breaks:
            left = 0
            for paragraph in breaks:
                right = paragraph.start()
                if right - left >= 120:
                    yield page, left, right, text[left:right]
                    left = paragraph.end()
                    while left < len(text) and text[left].isspace():
                        left += 1
            if left < len(text) and text[left:].strip():
                yield page, left, len(text), text[left:]
            continue
        start = 0
        while start < len(offsets):
            end = min(start + 200, len(offsets))
            if end < len(offsets):
                # Prefer a sentence or paragraph break in the last quarter.
                for i in range(end, start + 150, -1):
                    gap = text[offsets[i - 1][1]:offsets[i][0]]
                    if "\n" in gap or text[offsets[i - 1][1] - 1] in ".!?":
                        end = i
                        break
            left, right = offsets[start][0], offsets[end - 1][1]
            if right > left:
                yield page, left, right, text[left:right]
            if end == len(offsets):
                break
            start = end - 32
