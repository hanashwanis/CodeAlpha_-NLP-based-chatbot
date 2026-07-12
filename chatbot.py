"""
chatbot.py
----------
Core NLP logic for the FAQ chatbot:
 1. Loads a set of FAQ question-answer pairs.
 2. Preprocesses text (tokenize, remove stopwords, lemmatize).
 3. Vectorizes FAQ questions using TF-IDF.
 4. Matches a user's question to the most similar FAQ using cosine similarity.
"""

import json
import re
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# NLTK setup (tokenizer, stopwords, lemmatizer) with a safe fallback in case
# NLTK data cannot be downloaded (e.g. no internet access at runtime).
# ---------------------------------------------------------------------------
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    def _ensure_nltk_data():
        packages = [
            ("tokenizers/punkt", "punkt"),
            ("tokenizers/punkt_tab", "punkt_tab"),
            ("corpora/stopwords", "stopwords"),
            ("corpora/wordnet", "wordnet"),
            ("corpora/omw-1.4", "omw-1.4"),
        ]
        for path, name in packages:
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(name, quiet=True)

    _ensure_nltk_data()
    _STOPWORDS = set(stopwords.words("english"))
    _LEMMATIZER = WordNetLemmatizer()
    _NLTK_READY = True
except Exception:
    # Fallback: small built-in stopword list, no lemmatization.
    _NLTK_READY = False
    _STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
        "us", "them", "my", "your", "his", "its", "our", "their", "this",
        "that", "these", "those", "do", "does", "did", "doing", "to", "of",
        "in", "on", "for", "with", "about", "as", "by", "at", "from", "and",
        "or", "but", "if", "so", "than", "then", "there", "here", "can",
        "could", "will", "would", "should", "what", "how", "when", "where",
        "why", "which", "who",
    }


def preprocess(text: str) -> str:
    """
    Clean and normalize text:
      - lowercase
      - remove punctuation
      - tokenize
      - remove stopwords
      - lemmatize (if NLTK is available)
    Returns the cleaned text as a single space-joined string, ready for
    TF-IDF vectorization.
    """
    text = text.lower().strip()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if _NLTK_READY:
        tokens = word_tokenize(text)
    else:
        tokens = text.split()

    cleaned_tokens = []
    for token in tokens:
        if token in _STOPWORDS or not token.isalpha():
            continue
        if _NLTK_READY:
            token = _LEMMATIZER.lemmatize(token)
        cleaned_tokens.append(token)

    return " ".join(cleaned_tokens)


class FAQChatbot:
    """
    Loads an FAQ dataset and answers user queries by matching them to the
    most similar FAQ question using TF-IDF + cosine similarity.
    """

    def __init__(self, faq_path: str = "faqs.json", similarity_threshold: float = 0.25):
        self.similarity_threshold = similarity_threshold
        self.faqs = self._load_faqs(faq_path)

        self.raw_questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]

        # Preprocess all FAQ questions once, at startup.
        self.processed_questions = [preprocess(q) for q in self.raw_questions]

        # Fit TF-IDF vectorizer on the FAQ questions.
        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)

    @staticmethod
    def _load_faqs(path: str):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_response(self, user_query: str):
        """
        Returns a dict with the matched answer, matched question, and the
        similarity score, so the caller (CLI or web API) can decide how to
        present it.
        """
        if not user_query or not user_query.strip():
            return {
                "answer": "Please type a question so I can help you.",
                "matched_question": None,
                "score": 0.0,
            }

        cleaned_query = preprocess(user_query)

        if not cleaned_query:
            return {
                "answer": "I couldn't understand that. Could you rephrase your question?",
                "matched_question": None,
                "score": 0.0,
            }

        query_vector = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vector, self.question_vectors)[0]

        best_index = similarities.argmax()
        best_score = similarities[best_index]

        if best_score < self.similarity_threshold:
            return {
                "answer": "I'm not sure I understand. Could you rephrase your question, "
                          "or contact our support team for further help?",
                "matched_question": None,
                "score": float(best_score),
            }

        return {
            "answer": self.answers[best_index],
            "matched_question": self.raw_questions[best_index],
            "score": float(best_score),
        }


if __name__ == "__main__":
    # Simple command-line chat loop for quick testing without the web UI.
    bot = FAQChatbot(faq_path="faqs.json")
    print("FAQ Chatbot (type 'quit' to exit)\n" + "-" * 40)
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ("quit", "exit"):
            print("Bot: Goodbye!")
            break
        result = bot.get_response(user_input)
        print(f"Bot: {result['answer']}")
        if result["matched_question"]:
            print(f"     (matched FAQ: \"{result['matched_question']}\", "
                  f"score: {result['score']:.2f})")
