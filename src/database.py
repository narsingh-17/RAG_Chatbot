
import sqlite3

DB_PATH = "data/rag_database.db"


def create_database():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_name TEXT,
            chunk_text TEXT
        )
    """)

    conn.commit()
    conn.close()

    print("Database created successfully!")


def save_chunks(chunks, document_name):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Remove previous chunks of this document
    cursor.execute(
        "DELETE FROM document_chunks WHERE document_name = ?",
        (document_name,)
    )

    for chunk in chunks:
        cursor.execute("""
            INSERT INTO document_chunks
            (document_name, chunk_text)
            VALUES (?, ?)
        """, (document_name, chunk))

    conn.commit()
    conn.close()

    print("Chunks saved successfully!")
