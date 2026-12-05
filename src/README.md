# 🤖 Local Multi-PDF RAG Chatbot

An offline, interactive **Retrieval-Augmented Generation (RAG)** chatbot built with **Python, Streamlit, SQLite, and Scikit-learn**. Upload multiple digital or scanned PDFs (resumes, certificates, books, notes) and ask natural-language questions with page-level source citations and visual page previews.

---

## ✨ Key Features

- **Multi-Document Retrieval:** Query across multiple PDFs simultaneously or filter specific documents from the sidebar.
- **Digital + Scanned PDF Support (Hybrid OCR):** Extracts text natively via `PyPDF` and automatically falls back to contrast-enhanced **Windows OCR (`winocr`) + `PyMuPDF`** for scanned documents.
- **Hybrid Search & Anti-Hallucination Guardrails:** Combines **TF-IDF Cosine Similarity**, **Fuzzy Prefix Matching**, and **Synonym Expansion** with strict relevance thresholds—rejecting out-of-context questions instead of guessing.
- **Short & Long Response Modes:** Toggle between concise 1-line fact extraction and detailed paragraph context, with optional local LLM integration via **Ollama (`llama3.2:3b`)**.
- **Interactive ChatGPT-Style UI:** Includes 1-click quick prompts, streaming typewriter responses, in-app PDF page previews, per-document deletion, and `.txt` chat history export.

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Backend & Storage:** Python, SQLite3
- **Retrieval & NLP:** Scikit-learn (TF-IDF, Cosine Similarity), Regex, Difflib
- **PDF & OCR Processing:** PyPDF, PyMuPDF (`fitz`), WinOCR, Pillow
- **Optional Local LLM:** Ollama (`llama3.2:3b`)

---

## 🚀 Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/narsingh-17/Local-PDF-RAG-Chatbot.git](https://github.com/narsingh-17/Local-PDF-RAG-Chatbot.git)
   cd Local-PDF-RAG-Chatbot