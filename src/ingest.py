import os
from pypdf import PdfReader
import fitz
from pdf_reader import run_ocr
from text_chunker import create_chunks
from database import create_database, save_chunks


def ingest_pdf(pdf_path, document_name=None):
    if document_name is None:
        document_name = os.path.basename(pdf_path)

    os.makedirs("data", exist_ok=True)
    reader = PdfReader(pdf_path)
    fitz_doc = None
    chunks_with_pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if len(text.strip()) < 20:
            if fitz_doc is None:
                fitz_doc = fitz.open(pdf_path)
            pix = fitz_doc[page_num - 1].get_pixmap(dpi=250)
            text = run_ocr(pix.tobytes("png")) or ""

        if text.strip():
            page_chunks = create_chunks(text, chunk_size=150, overlap=30)
            for ch in page_chunks:
                chunks_with_pages.append((page_num, ch))

    if fitz_doc:
        fitz_doc.close()

    create_database()
    save_chunks(chunks_with_pages, document_name)