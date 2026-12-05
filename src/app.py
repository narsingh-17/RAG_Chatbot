import streamlit as st
import os
import sys
import time
import sqlite3
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ingest import ingest_pdf
from search import search_chunks, extract_answer

st.set_page_config(
    page_title="Local PDF RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for clean ChatGPT-like look
st.markdown("""
<style>
    .stButton>button {
        border-radius: 8px;
    }
    .doc-badge {
        background-color: #1e293b;
        color: #38bdf8;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        display: inline-block;
        margin-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def get_indexed_documents():
    """Database में मौजूद सभी PDFs और उनके chunks की गिनती लाता है"""
    if not os.path.exists("data/rag_database.db"):
        return []
    conn = sqlite3.connect("data/rag_database.db")
    try:
        rows = conn.execute(
            "SELECT document_name, COUNT(*) FROM document_chunks GROUP BY document_name"
        ).fetchall()
        return rows
    except Exception:
        return []
    finally:
        conn.close()


def delete_single_document(doc_name):
    conn = sqlite3.connect("data/rag_database.db")
    conn.execute("DELETE FROM document_chunks WHERE document_name = ?", (doc_name,))
    conn.commit()
    conn.close()


def stream_text(text):
    """ChatGPT जैसा typing animation"""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.025)


# ================= SIDEBAR =================
with st.sidebar:
    st.title("📂 Document Hub")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("⚡ Process PDFs", type="primary", use_container_width=True):
        progress = st.progress(0)
        for i, uploaded_file in enumerate(uploaded_files):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name
            try:
                ingest_pdf(tmp_path, uploaded_file.name)
            finally:
                os.remove(tmp_path)
            progress.progress((i + 1) / len(uploaded_files))
        st.success("✅ All PDFs indexed!")
        st.rerun()

    st.divider()

    # Indexed PDFs दिखाएं और अलग-अलग delete करने का विकल्प दें
    indexed_docs = get_indexed_documents()
    st.subheader(f"📚 Active PDFs ({len(indexed_docs)})")

    selected_docs = []
    if indexed_docs:
        for doc_name, chunk_count in indexed_docs:
            col1, col2 = st.columns([4, 1])
            with col1:
                if st.checkbox(f"{doc_name} ({chunk_count})", value=True, key=f"chk_{doc_name}"):
                    selected_docs.append(doc_name)
            with col2:
                if st.button("🗑️", key=f"del_{doc_name}", help=f"Remove {doc_name}"):
                    delete_single_document(doc_name)
                    st.rerun()
    else:
        st.info("No PDFs indexed yet. Upload and click Process PDFs.")

    st.divider()

    # Answer Mode और Controls
    answer_mode = st.radio("📝 Response Style:", ["Short", "Long"], horizontal=True)

    if st.session_state.messages:
        chat_export = "\n\n".join(
            [f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages]
        )
        st.download_button(
            "📥 Download Chat",
            data=chat_export,
            file_name="rag_chat_history.txt",
            mime="text/plain",
            use_container_width=True
        )

    if st.button("🧹 Reset All", use_container_width=True):
        if os.path.exists("data/rag_database.db"):
            conn = sqlite3.connect("data/rag_database.db")
            conn.execute("DELETE FROM document_chunks")
            conn.commit()
            conn.close()
        st.session_state.messages = []
        st.rerun()


# ================= MAIN CHAT AREA =================
st.title("🤖 Smart PDF RAG Chatbot Assistant")
st.caption("Ask anything from your uploaded PDFs — get instant, grounded answers with source citations.")



# Purani chat history dikhayein
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input box ya Quick-Ask button se aaya sawal
user_input = st.chat_input("Ask a question from your selected PDF(s)...")
prompt = user_input or st.session_state.pending_question
st.session_state.pending_question = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not indexed_docs:
            answer = "⚠️ Please upload and process at least one PDF from the sidebar first."
            st.warning(answer)
        else:
            with st.spinner("Searching documents..."):
                all_results = search_chunks(prompt)
                # केवल Sidebar में tick किए गए PDFs से ही जवाब दें
                filtered_results = [r for r in all_results if r["document"] in selected_docs]
                answer = extract_answer(prompt, filtered_results, answer_mode=answer_mode)

            st.write_stream(stream_text(answer))

            if filtered_results:
                with st.expander("🔍 View Source Evidence & Confidence Score"):
                    for r in filtered_results:
                        st.markdown(
                            f"<span class='doc-badge'>📄 {r['document']} | Page {r.get('page', 1)} | Score: {r['score']}</span>",
                            unsafe_allow_html=True
                        )
                        st.caption(r["text"])

    st.session_state.messages.append({"role": "assistant", "content": answer})