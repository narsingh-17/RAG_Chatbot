
from pdf_reader import extract_text


def create_chunks(text, chunk_size=100, overlap=20):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    text = extract_text("data/sample.pdf")

    chunks = create_chunks(text)

    print("PDF successfully divided into chunks!")
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {i}")
        print("Word count:", len(chunk.split()))
        print("-" * 30)
