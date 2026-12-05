
import sys
import io
from PIL import Image, ImageEnhance, ImageOps
from pypdf import PdfReader
import fitz  # PyMuPDF


def run_ocr(img_bytes):
    img = Image.open(io.BytesIO(img_bytes))
    img = ImageOps.grayscale(img)
    img = ImageEnhance.Contrast(img).enhance(2.0)

    if sys.platform == "win32":
        import asyncio
        import winocr
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(winocr.recognize_pil(img, lang="en"))
            return result.text
        finally:
            loop.close()
    else:
        import pytesseract
        return pytesseract.image_to_string(img)


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    if len(full_text.strip()) < 20:
        doc = fitz.open(pdf_path)
        for page in doc:
            pix = page.get_pixmap(dpi=250)
            page_text = run_ocr(pix.tobytes("png"))
            if page_text:
                full_text += page_text + "\n"
        doc.close()

    return full_text