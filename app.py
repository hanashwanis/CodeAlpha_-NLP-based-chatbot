"""
app.py
------
Flask web server that serves the chat UI and exposes a /api/chat endpoint
which the front-end calls to get FAQ-matched answers.
"""

from flask import Flask, render_template, request, jsonify
from chatbot import FAQChatbot

app = Flask(__name__)
bot = FAQChatbot(faq_path="faqs.json")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "")

    result = bot.get_response(user_message)

    return jsonify({
        "answer": result["answer"],
        "matched_question": result["matched_question"],
        "score": round(result["score"], 3),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
