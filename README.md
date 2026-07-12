# QueryBot — FAQ Chatbot

An NLP-based chatbot that answers user questions by matching them to a set of predefined FAQs using **TF-IDF vectorization** and **cosine similarity**. Submitted for **TASK 2: Chatbot for FAQs**.

## Project Structure
```
faq_chatbot/
├── app.py              # Flask server (web UI + /api/chat endpoint)
├── chatbot.py           # Core NLP logic: preprocessing + similarity matching
├── faqs.json             # FAQ knowledge base (question–answer pairs)
├── requirements.txt
├── templates/
│   └── index.html        # Chat UI page
└── static/
    ├── style.css          # Chat UI styling
    └── script.js           # Chat UI frontend logic
```

## Requirements Covered

| Requirement | Implementation |
|---|---|
| Collect FAQs related to a topic | 15 question–answer pairs (e-commerce/customer support theme) in `faqs.json` |
| Preprocess text using NLP libraries | `chatbot.py` uses **NLTK** for tokenization, stopword removal, and lemmatization |
| Match user question to most similar FAQ | **TF-IDF** vectorization (scikit-learn) + **cosine similarity** |
| Display best matching answer as chatbot response | Returned via `/api/chat` and shown in the chat UI / console |
| Optional: simple chat UI | Flask + HTML/CSS/JS chat interface with message bubbles |

## How It Works

1. **FAQ dataset** — `faqs.json` holds a list of `{question, answer}` pairs.
2. **Preprocessing** (`preprocess()` in `chatbot.py`) — for both the FAQ questions (at startup) and every user query:
   - Lowercase the text
   - Remove punctuation
   - Tokenize into words (NLTK `word_tokenize`)
   - Remove stopwords ("is", "how", "the", etc.)
   - Lemmatize each word to its root form (NLTK `WordNetLemmatizer`)
3. **Vectorization** — all cleaned FAQ questions are fitted into a `TfidfVectorizer`, producing a matrix of TF-IDF vectors.
4. **Matching** — when a user sends a message, it's cleaned the same way, transformed into a TF-IDF vector using the *same* fitted vectorizer, and compared against every FAQ vector using **cosine similarity**.
5. **Response** — the FAQ with the highest similarity score is selected. If the best score is below a threshold (0.25 by default), the bot admits it doesn't understand instead of guessing.

## Running Locally

```bash
# 1. Clone the repo and move into the project folder
cd faq_chatbot

# 2. Install dependencies
pip install -r requirements.txt

# 3. (First run only) NLTK will auto-download its data (punkt, stopwords, wordnet).
#    This requires an internet connection the first time.

# 4a. Run the web chat UI
python app.py
# then open http://127.0.0.1:5000 in your browser

# 4b. OR run the console version (no Flask/UI needed)
python chatbot.py
```

## Example Interaction

```
You: i forgot my password, how do i get back in
Bot: Go to Settings, then Security, then click 'Reset Password'.
     A reset link will be sent to your registered email address.
     (matched FAQ: "How do I reset my password?", score: 0.71)

You: what's up with the weather today
Bot: I'm not sure I understand. Could you rephrase your question,
     or contact our support team for further help?
```

## Customizing for a Different Topic/Product

Just edit `faqs.json` — replace the questions and answers with ones relevant to your product, course, or organization. No code changes are needed; the vectorizer refits automatically on whatever is in the file when the app starts.

## Known Limitation & Future Improvement

TF-IDF + cosine similarity matches based on **shared words**, not full semantic meaning — so a query like *"can I get my money back"* won't match a FAQ phrased as *"What is your return policy?"* since they share no words. This is expected behavior for this technique and is why the confidence threshold exists (it's safer to say "I don't understand" than to guess wrong).

For a stronger, meaning-aware matcher, `TfidfVectorizer` + `cosine_similarity` in `chatbot.py` can be swapped for **sentence embeddings** (e.g. `sentence-transformers`'s `all-MiniLM-L6-v2` model), which would understand paraphrased questions much better while keeping the exact same matching pipeline shape (`get_response()` still just needs the FAQ with the highest similarity score).

## Tech Stack
- Python 3
- Flask (web server)
- NLTK (tokenization, stopwords, lemmatization)
- scikit-learn (TF-IDF vectorizer, cosine similarity)
- HTML/CSS/JavaScript (chat UI)
