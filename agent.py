import re
import os
import json
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def simple_sent_tokenize(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]


def clean_sentence(sentence):
    sentence = sentence.strip()
    if not sentence:
        return ""
    if re.match(r'^[#*=\-\s]{2,}$', sentence):
        return ""
    low = sentence.lower()
    if low.startswith("##") or low.startswith("#"):
        return ""
    if "study notes" in low and len(sentence.split()) < 20:
        return ""
    if re.search(r'={3,}', sentence):
        return ""
    sentence = re.sub(r'\s+', ' ', sentence)
    return sentence.strip()



#Agents
class MemoryAgent:
    def __init__(self):
        self.memory = {}
        self.history = []

    def store(self, question, answer):
        key = question.strip().lower()
        now = datetime.now().strftime("%H:%M")
        if key in self.memory:
            self.memory[key]["count"] += 1
            self.memory[key]["last_seen"] = now
        else:
            self.memory[key] = {"answer": answer, "count": 1,
                                 "first_seen": now, "last_seen": now}
        self.history.append({"q": question, "a": answer})

    def recall(self, question):
        return self.memory.get(question.strip().lower())

    def get_revisited(self):
        return {k: v for k, v in self.memory.items() if v["count"] > 1}

    def summary(self):
        topics = []
        for i, (q, data) in enumerate(self.memory.items(), 1):
            topics.append({
                "index": i,
                "question": q,
                "count": data["count"],
                "first_seen": data["first_seen"]
            })
        return topics

    def reset(self):
        self.memory = {}
        self.history = []


class KnowledgeAgent:
    def __init__(self):
        self.chunks = []
        self.vectorizer = None
        self.doc_vectors = None
        self.ready = False
        self.source_name = None

    def load(self, text, source_name="uploaded file"):
        self.source_name = source_name
        text = re.sub(r"\s+", " ", text).strip()
        sentences = simple_sent_tokenize(text)
        chunk_size = 3
        self.chunks = []
        for i in range(0, len(sentences), max(1, chunk_size - 1)):
            chunk = " ".join(sentences[i: i + chunk_size])
            if len(chunk.strip()) > 20:
                self.chunks.append(chunk)
        if not self.chunks:
            return False
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)
        self.doc_vectors = self.vectorizer.fit_transform(self.chunks)
        self.ready = True
        return True

    def answer(self, query, top_k=2, threshold=0.05):
        if not self.ready:
            return None
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.doc_vectors)[0]
        top_indices = np.argsort(sims)[::-1][:top_k]
        selected = [i for i in top_indices if sims[i] > threshold]
        if not selected:
            return None

        parts = [self.chunks[i] for i in selected]
        sentences = []
        seen = set()
        for part in parts:
            for sentence in simple_sent_tokenize(part):
                normalized = re.sub(r"\s+", " ", sentence.strip())
                if normalized and normalized not in seen:
                    sentences.append(normalized)
                    seen.add(normalized)
        return "\n\n".join(sentences)


class QueryProcessor:
    SYNONYMS = {
        "agent": "ai agent autonomous system",
        "agents": "ai agents autonomous systems",
        "memory": "storage recall context state",
        "tool": "function api external call",
        "llm": "language model gpt claude ai",
        "vector": "embedding similarity tfidf",
        "route": "routing dispatch classify",
        "rag": "retrieval augmented generation",
        "prompt": "instruction input system message",
    }

    def process(self, query):
        q = query.lower()
        q = re.sub(r"[^\w\s]", "", q)
        for k, v in self.SYNONYMS.items():
            if k in q:
                q += " " + v
        return q


class QueryRouter:
    SUMMARY_KW  = ["summary", "what did i study", "recap", "progress", "topics covered", "session"]
    HISTORY_KW  = ["history", "previous questions", "what did i ask", "past"]
    REVISIT_KW  = ["revisit", "weak topics", "what should i review", "struggled"]

    def route(self, q):
        q = q.lower()
        if any(k in q for k in self.SUMMARY_KW):  return "summary"
        if any(k in q for k in self.HISTORY_KW):  return "history"
        if any(k in q for k in self.REVISIT_KW):  return "revisit"
        return "knowledge"




@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    fname = f.filename or "file"

    if fname.endswith(".pdf"):
        if not PDF_SUPPORT:
            return jsonify({"error": "PyPDF2 not installed on server. Install it with: pip install PyPDF2"}), 400
        try:
            reader = PdfReader(f)
            text = " ".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            return jsonify({"error": "Failed to read PDF file", "details": str(e)}), 400
    else:
        text = f.read().decode("utf-8", errors="ignore")

    if not text.strip():
        return jsonify({"error": "Could not extract text from file"}), 400

    memory.reset()
    ok = knowledge.load(text, source_name=fname)
    if not ok:
        return jsonify({"error": "Could not index file — too little text?"}), 400

    return jsonify({
        "success": True,
        "chunks": len(knowledge.chunks),
        "source": fname
    })
