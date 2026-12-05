
import sqlite3

DB_PATH = "data/rag_database.db"


def get_all_chunks():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, document_name, chunk_text
        FROM document_chunks
    """)

    results = cursor.fetchall()

    conn.close()

    return results


if __name__ == "__main__":

    chunks = get_all_chunks()

    print("Total chunks retrieved:", len(chunks))

    for chunk in chunks:

        print("\nChunk ID:", chunk[0])
        print("Document:", chunk[1])
        print("Text:")
        print(chunk[2])
        print("-" * 50)
