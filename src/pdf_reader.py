import asyncio
import io
from PIL import Image
from pypdf import PdfReader
import fitz  # PyMuPDF
import winocr


def _run_windows_ocr(img_bytes):
    img = Image.open(io.BytesIO(img_bytes))
    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(winocr.recognize_pil(img, lang="en"))
        return result.text
    finally:
        loop.close()


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    full_text = ""

    # 1. पहले normal digital text निकालें
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    # 2. अगर PDF scanned image है (text खाली है), तो Windows OCR चलाएँ
    if len(full_text.strip()) < 20:
        print("Scanned PDF detected! Running Windows OCR...")
        doc = fitz.open(pdf_path)
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            page_text = _run_windows_ocr(img_bytes)
            if page_text:
                full_text += page_text + "\n"

    return full_text