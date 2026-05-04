from flask import Flask, request, jsonify, send_from_directory
from agent import MemoryAgent, KnowledgeAgent, QueryProcessor, QueryRouter
from PyPDF2 import PdfReader

import json

app = Flask(__name__, static_folder=".")

memory = MemoryAgent()
knowledge = KnowledgeAgent()
processor = QueryProcessor()
router = QueryRouter()

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]

    if f.filename.endswith(".pdf"):
        reader = PdfReader(f)
        text = " ".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = f.read().decode("utf-8")

    memory.reset()
    knowledge.load(text)

    return jsonify({"success": True})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = (data or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "Empty question"}), 400

    if not knowledge.ready:
        return jsonify({
            "answer": "📂 Please upload a study material (PDF or TXT) first!",
            "type": "system"
        })

    route = router.route(question)

    if route == "summary":
        topics = memory.summary()
        return jsonify({"answer": json.dumps(topics), "type": "summary"})

    if route == "history":
        hist = [h["q"] for h in memory.history]
        return jsonify({"answer": json.dumps(hist), "type": "history"})

    if route == "revisit":
        rev = memory.get_revisited()
        items = [{"q": k, "count": v["count"]} for k, v in rev.items()]
        return jsonify({"answer": json.dumps(items), "type": "revisit"})

    processed = processor.process(question)
    past = memory.recall(question)
    answer = knowledge.answer(processed)

    memory_note = None
    if past and past["count"] >= 1:
        memory_note = f"You've asked about this {past['count']} time(s) before (first at {past['first_seen']})."

    if not answer:
        response = "🤔 I couldn't find anything relevant in your notes for that. Try rephrasing!"
        resp_type = "miss"
    else:
        response = answer
        resp_type = "answer"

    memory.store(question, response)
    return jsonify({"answer": response, "type": resp_type, "memory_note": memory_note})


@app.route("/reset", methods=["POST"])
def reset():
    memory.reset()
    return jsonify({"success": True})


if __name__ == "__main__":
    print("\nStudy Buddy running at http://localhost:5000\n")
    app.run(debug=True, port=5000)