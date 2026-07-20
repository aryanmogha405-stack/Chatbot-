"""
TASK 2: Chatbot for FAQs
------------------------
Matches a user's question to the most similar FAQ using TF-IDF + cosine similarity.

Install requirements first:
    pip install scikit-learn nltk

Run:
    python chatbot.py
"""

import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

# ---------- Your FAQ dataset (edit this for your own topic/product) ----------
FAQS = [
    {"question": "What are your working hours?",
     "answer": "We are open Monday to Friday, 9 AM to 6 PM."},
    {"question": "How do I reset my password?",
     "answer": "Go to Settings > Account > Reset Password and follow the instructions."},
    {"question": "Do you offer refunds?",
     "answer": "Yes, refunds are available within 30 days of purchase."},
    {"question": "How can I contact customer support?",
     "answer": "You can email support@example.com or call our helpline."},
    {"question": "Where is my order?",
     "answer": "You can track your order status from the 'My Orders' section of your account."},
    {"question": "Do you ship internationally?",
     "answer": "Yes, we ship to over 50 countries worldwide."},
]


def preprocess(text: str) -> str:
    """Lowercase, remove punctuation, remove stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words)


class FAQChatbot:
    def __init__(self, faqs):
        self.faqs = faqs
        self.questions_clean = [preprocess(f["question"]) for f in faqs]
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.questions_clean)

    def get_response(self, user_input: str, threshold: float = 0.3):
        clean_input = preprocess(user_input)
        user_vec = self.vectorizer.transform([clean_input])
        similarities = cosine_similarity(user_vec, self.tfidf_matrix)[0]

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < threshold:
            return "Sorry, I don't have an answer for that. Could you rephrase your question?"
        return self.faqs[best_idx]["answer"]


def main():
    bot = FAQChatbot(FAQS)
    print("FAQ Chatbot (type 'quit' to exit)")
    print("-" * 40)
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Goodbye!")
            break
        response = bot.get_response(user_input)
        print(f"Bot: {response}")


if __name__ == "__main__":
    main()
