import re
from difflib import SequenceMatcher
from collections import defaultdict
from retrieve import get_all_chunks
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "am", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might",
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for", "with",
    "of", "by", "from", "about", "as", "into", "like", "through", "after", "over",
    "you", "your", "yours", "me", "my", "mine", "i", "we", "our", "they", "their",
    "this", "that", "these", "those", "it", "its", "type", "types", "tell", "give",
    "please", "show", "find", "explain", "describe", "mention", "list", "pdf", "document", "file",
    "details", "information", "info", "content", "summary", "about", "certificate"
}

SYNONYMS = {
    "category": {"category", "caste", "tribe", "trite", "schedule", "scheduled", "obc", "sc", "st", "general", "ews"},
    "caste": {"caste", "category", "tribe", "trite", "schedule", "scheduled", "gond"},
    "skills": {"skills", "skill", "programming", "technologies", "tools", "frameworks"},
    "skill": {"skills", "skill", "programming", "technologies", "tools", "frameworks"},
    "hostel": {"hostel", "hosteller", "hostellers", "room", "accommodation", "warden", "mess"},
    "hosteller": {"hostel", "hosteller", "hostellers", "room", "accommodation", "warden", "mess"},
    "name": {"candidate", "applicant", "student", "father", "mr", "ms", "mrs", "shri"},
    "referance": {"reference", "number", "no", "id", "serial"},
    "reference": {"reference", "number", "no", "id", "serial"},
    "state": {"state", "chhattisgarh", "pradesh", "government"},
    "district": {"district", "surajpur", "suralpur", "tehsil", "village"},
}


def _tokenize(text):
    words = re.findall(r"[a-zA-Z0-9+#]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def _expand_tokens(tokens):
    expanded = set(tokens)
    for t in tokens:
        if t in SYNONYMS:
            expanded.update(SYNONYMS[t])
    return expanded


def _fuzzy_match_count(q_tokens, chunk_tokens):
    matches = set()
    for qt in q_tokens:
        for ct in chunk_tokens:
            if qt == ct:
                matches.add(qt)
            elif len(qt) >= 5 and len(ct) >= 5 and qt[:5] == ct[:5]:
                matches.add(qt)
            elif len(qt) >= 4 and len(ct) >= 4 and SequenceMatcher(None, qt, ct).ratio() >= 0.80:
                matches.add(qt)
    return matches


def search_chunks(question, top_k_per_doc=3):
    records = get_all_chunks()
    if not records:
        return []

    parsed_records = []
    for rec in records:
        if len(rec) == 4:
            parsed_records.append((rec[1], rec[2], rec[3]))
        else:
            parsed_records.append((rec[1], 1, rec[2]))

    q_lower = question.lower().strip()

    # Personal / Document Header सवालों के लिए पहला chunk (Page 1) हमेशा शामिल करें
    header_triggers = ["my name", "who am i", "father", "referance", "reference", "state", "district", "village", "category"]
    if any(p in q_lower for p in header_triggers):
        doc_results = defaultdict(list)
        for doc_name, page_num, chunk_text in parsed_records:
            if len(doc_results[doc_name]) < 2:
                doc_results[doc_name].append({
                    "document": doc_name,
                    "page": page_num,
                    "score": 1.0,
                    "text": chunk_text
                })
        final = []
        for items in doc_results.values():
            final.extend(items)
        return final

    overview_phrases = ["what is in", "what do you have", "what's in", "summarize", "summary", "overview"]
    raw_q_tokens = _tokenize(question)
    if any(p in q_lower for p in overview_phrases) or not raw_q_tokens:
        doc_results = defaultdict(list)
        for doc_name, page_num, chunk_text in parsed_records:
            if len(doc_results[doc_name]) < top_k_per_doc:
                doc_results[doc_name].append({
                    "document": doc_name,
                    "page": page_num,
                    "score": 1.0,
                    "text": chunk_text
                })
        final = []
        for items in doc_results.values():
            final.extend(items)
        return final

    q_tokens = _expand_tokens(raw_q_tokens)

    all_texts = [r[2] for r in parsed_records]
    tfidf_scores = [0.0] * len(parsed_records)
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        all_vectors = vectorizer.fit_transform(all_texts)
        q_vector = vectorizer.transform([" ".join(q_tokens)])
        tfidf_scores = cosine_similarity(q_vector, all_vectors)[0]
    except ValueError:
        pass

    doc_results = defaultdict(list)
    for idx, (doc_name, page_num, chunk_text) in enumerate(parsed_records):
        combined_tokens = _tokenize(f"{doc_name} {chunk_text}")
        matched_words = _fuzzy_match_count(q_tokens, combined_tokens)
        keyword_ratio = len(matched_words) / len(raw_q_tokens)

        if len(matched_words) >= 1 or tfidf_scores[idx] > 0.08:
            hybrid_score = (0.4 * float(tfidf_scores[idx])) + (0.6 * min(keyword_ratio, 1.0))
            doc_results[doc_name].append({
                "document": doc_name,
                "page": page_num,
                "score": round(hybrid_score, 3),
                "text": chunk_text
            })

    final_results = []
    for doc_name, items in doc_results.items():
        items.sort(key=lambda x: x["score"], reverse=True)
        final_results.extend(items[:top_k_per_doc])

    final_results.sort(key=lambda x: x["score"], reverse=True)
    return final_results


def _clean_ocr_typos(text):
    fixes = {
        r"Schedule\s+Trite[s]?": "Scheduled Tribe",
        r"Scheduled\s+Trite[s]?": "Scheduled Tribe",
        r"Suralpur": "Surajpur",
        r"artide\s+342": "Article 342",
        r"sectm": "Section",
        r"Therefote": "Therefore",
    }
    for pattern, replacement in fixes.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def _extract_short_fact(question, full_doc_text, doc_name):
    """Specific सवालों को पहले चेक करता है ताकि 'caste certificate' लिखने पर भी State/Ref No ही निकले"""
    q_lower = question.lower()
    clean_text = _clean_ocr_typos(full_doc_text)

    # 1. Reference Number पूछने पर (spelling 'referance' या 'reference' दोनों)
    if "referance" in q_lower or "reference" in q_lower or "certificate number" in q_lower:
        m = re.search(r"\b(\d{3,4}[-.]\d{2}[-.]\d{5,7})\b", clean_text)
        if m:
            return f"**Reference Number:** {m.group(1)} *(Source: {doc_name})*"

    # 2. State पूछने पर (भले ही सवाल में 'caste certificate' लिखा हो)
    if "state" in q_lower:
        m = re.search(r"state\s+of\s+([A-Z][a-z]+)", clean_text, re.IGNORECASE)
        if m:
            return f"**State:** {m.group(1)} *(Source: {doc_name})*"

    # 3. District / Address / Village / Tehsil पूछने पर
    if any(w in q_lower for w in ["district", "village", "tehsil", "address"]):
        dist = re.search(r"District\s+([A-Z][a-z]+)", clean_text, re.IGNORECASE)
        teh = re.search(r"Tehsil\s+([A-Z\s]+?)(?=\s+District)", clean_text, re.IGNORECASE)
        vil = re.search(r"resident\s+of\s+([A-Z]+)\s+village", clean_text, re.IGNORECASE)
        parts = []
        if vil:
            parts.append(f"Village: {vil.group(1)}")
        if teh:
            parts.append(f"Tehsil: {teh.group(1).strip()}")
        if dist:
            parts.append(f"District: {dist.group(1)}")
        if parts:
            return f"**Address:** {', '.join(parts)} *(Source: {doc_name})*"

    # 4. Father's Name पूछने पर
    if "father" in q_lower:
        m = re.search(r"Father\s+(SHRI\s+[A-Z\s]+?)(?=\s+resident|\s+KOREYA|\s+It is|\n|$)", clean_text)
        if m:
            return f"**Father's Name:** {m.group(1).strip()} *(Source: {doc_name})*"

    # 5. Candidate Name पूछने पर
    if "name" in q_lower or "who am i" in q_lower:
        m = re.search(r"([A-Z]{2,}\s+[A-Z]{2,})(?=\s+Father|\s+AI\s+&|\n)", clean_text)
        if m:
            return f"**Name:** {m.group(1).strip()} *(Source: {doc_name})*"

    # 6. Category / Caste पूछने पर (अब सबसे अंत में, ताकि State/Ref No को ओवरराइड न करे)
    if "category" in q_lower or "caste" in q_lower:
        cat_match = re.search(r"(Scheduled Tribe|Other Backward Class(?:es)?|Scheduled Caste|General|EWS)", clean_text, re.IGNORECASE)
        subcaste_match = re.search(r"as\s+([A-Z][a-z]+)\s+and\s+such\s+caste", clean_text)
        if cat_match:
            cat = cat_match.group(1)
            sub = f" ({subcaste_match.group(1)})" if subcaste_match else ""
            return f"**Category:** {cat}{sub} *(Source: {doc_name})*"

    # 7. Skills पूछने पर
    if "skill" in q_lower:
        m = re.search(r"(Technical Skills.*?)(?=Projects|Education|Experience|$)", clean_text, re.IGNORECASE | re.DOTALL)
        if m:
            return f"**{m.group(1).strip()}** *(Source: {doc_name})*"

    # 8. सामान्य सवालों के लिए सबसे relevant 1-2 वाक्य
    q_tokens = _expand_tokens(_tokenize(question))
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', clean_text) if len(s.strip()) > 10]
    matched = [s for s in sentences if _fuzzy_match_count(q_tokens, _tokenize(s))]
    if matched:
        return f"{' '.join(matched[:2])} *(Source: {doc_name})*"

    return f"{clean_text[:180].strip()}... *(Source: {doc_name})*"


def extract_answer(question, results, answer_mode="Short"):
    if not results:
        return "❌ **No relevant information found.** Your question does not match the content of the uploaded PDF(s)."

    if answer_mode == "Long":
        sections = []
        seen_docs = set()
        for res in results:
            doc = res["document"]
            if doc not in seen_docs:
                seen_docs.add(doc)
                doc_chunks = [_clean_ocr_typos(r["text"]) for r in results if r["document"] == doc]
                sections.append(f"**📄 Source:** `{doc}` (Page {res['page']})\n\n" + "\n\n".join(doc_chunks))
        return "\n\n---\n\n".join(sections)

    context = "\n\n".join(
        [f"[Source PDF: {r['document']} | Page {r['page']}]\n{_clean_ocr_typos(r['text'])}" for r in results]
    )

    try:
        import ollama
        prompt = f"""Answer the user's question in ONE short, direct sentence using ONLY the PDF Context below.
Mention the Source PDF name in brackets at the end.
If the answer is not in the context, reply ONLY with:
"❌ No relevant information found. Your question does not match the content of the uploaded PDF(s)."

PDF Context:
{context}

User Question: {question}
Short Answer:"""

        response = ollama.chat(
            model="llama3.2:3b",
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"]

    except Exception:
        # एक ही PDF के सभी chunks जोड़कर exact fact निकालें ताकि page के शुरुआत वाला Reference Number न छूटे
        doc_texts = defaultdict(list)
        for res in results:
            doc_texts[res["document"]].append(res["text"])

        short_answers = []
        for doc, texts in doc_texts.items():
            combined_doc_text = " ".join(texts)
            short_answers.append(_extract_short_fact(question, combined_doc_text, doc))
        return "\n\n".join(short_answers)