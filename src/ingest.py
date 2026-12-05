
import os
from pdf_reader import extract_text
from text_chunker import create_chunks
from database import create_database, save_chunks


def ingest_pdf(pdf_path, document_name=None):

    print("Reading PDF...")
    text = extract_text(pdf_path)

    print("Creating chunks...")
    chunks = create_chunks(
        text,
        chunk_size=200,
        overlap=30
    )

    print("Creating database...")
    create_database()

    print("Saving chunks...")
    if document_name is None:
        document_name = os.path.basename(pdf_path)

    save_chunks(chunks, document_name)

    print("Ingestion completed successfully!")
    print("Total chunks saved:", len(chunks))


if __name__ == "__main__":
    ingest_pdf("data/sample.pdf")
