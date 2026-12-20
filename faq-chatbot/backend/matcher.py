"""Module 3: TF-IDF Vectorization & Cosine Similarity FAQ Matcher.

How does the "brain" of this FAQ chatbot work?
1. Load FAQs from Module 1 (data/faqs.json).
2. Preprocess every FAQ question using Module 2 (preprocessor.py).
3. Fit a TfidfVectorizer on the processed FAQ questions ("training"):
   - TF (Term Frequency) measures how often a word appears in a question.
   - IDF (Inverse Document Frequency) gives *higher weight* to rare, distinctive
     words (like "refund" or "2fa") and *lower weight* to words that appear in
     many FAQ questions (like "account" or "cloudnote").
4. When a user asks a question, preprocess it and transform it into the *same*
   TF-IDF vector space, then compute cosine similarity against every FAQ vector.
   Cosine similarity ranges from 0.0 (no overlap) to 1.0 (identical direction).
5. If the highest score meets or exceeds `threshold`, return that FAQ's answer.
   Otherwise, return a polite fallback message instead of guessing wildly.

You can test this module standalone from the project root:
    python backend/matcher.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Allow running both as a package (`from backend.matcher import FAQMatcher`)
# and directly as a script (`python backend/matcher.py`).
try:
    from .preprocessor import preprocess, tokenize_and_filter
except ImportError:
    from preprocessor import preprocess, tokenize_and_filter

DEFAULT_FAQ_PATH = Path(__file__).resolve().parent / "data" / "faqs.json"
DEFAULT_THRESHOLD = 0.25
FALLBACK_MESSAGE = (
    "I'm sorry, I couldn't find a confident answer to that question. "
    "Try rephrasing your question, or pick one of the suggested topics."
)


class FAQMatcher:
    """Matches user queries against a JSON FAQ dataset using TF-IDF + cosine similarity."""

    def __init__(
        self,
        faq_path: str | Path = DEFAULT_FAQ_PATH,
        threshold: float = DEFAULT_THRESHOLD,
        fallback_message: str = FALLBACK_MESSAGE,
    ) -> None:
        self.faq_path = Path(faq_path)
        self.threshold = threshold
        self.fallback_message = fallback_message

        self.faqs: List[Dict[str, Any]] = []
        self.processed_questions: List[str] = []

        # token_pattern=r"(?u)\b\w+\b" prevents scikit-learn from dropping short
        # meaningful words like "no" or "2fa". ngram_range=(1, 2) lets the matcher
        # reward matching two-word phrases like "not sync" or "credit card".
        self.vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
        )
        self.tfidf_matrix = None

        self.load_faqs()
        self.train()

    def load_faqs(self) -> List[Dict[str, Any]]:
        """Load and validate FAQ entries from the JSON file (Module 1)."""
        if not self.faq_path.exists():
            raise FileNotFoundError(f"FAQ dataset not found at: {self.faq_path}")

        with self.faq_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list) or not data:
            raise ValueError("faqs.json must contain a non-empty JSON list of FAQ objects.")

        required_keys = {"id", "question", "answer", "category"}
        for index, item in enumerate(data):
            missing = required_keys - set(item.keys())
            if missing:
                raise ValueError(f"FAQ entry at index {index} is missing keys: {sorted(missing)}")

        self.faqs = data
        return self.faqs

    def train(self) -> None:
        """Preprocess all FAQ questions and fit the TF-IDF vectorizer.

        We call `fit_transform()` here ONCE on the FAQ dataset so the vectorizer
        learns the vocabulary and IDF weights. At query time, we will call only
        `transform()` so new user messages are compared in the exact same space.
        """
        self.processed_questions = [preprocess(faq["question"]) for faq in self.faqs]
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

    def match(self, query: str) -> Dict[str, Any]:
        """Find the best matching FAQ for a user query and enforce the fallback threshold.

        Returns a dictionary containing:
            - matched (bool)          : True if score >= threshold
            - reply (str)             : FAQ answer or polite fallback message
            - matched_question (str?) : Original FAQ question, or None on fallback
            - category (str?)         : FAQ category, or None on fallback
            - score (float)           : Cosine similarity score in [0.0, 1.0]
            - tokens (str)            : Space-separated preprocessed query tokens
            - token_list (list[str])  : Preprocessed query tokens as a list
            - faq (dict?)             : Full FAQ dictionary, or None on fallback
        """
        tokens_list = tokenize_and_filter(query)
        tokens_str = " ".join(tokens_list)

        # If nothing meaningful remains after preprocessing, return fallback safely.
        if not tokens_str or self.tfidf_matrix is None:
            return {
                "matched": False,
                "reply": self.fallback_message,
                "matched_question": None,
                "category": None,
                "score": 0.0,
                "tokens": tokens_str,
                "token_list": tokens_list,
                "faq": None,
            }

        # Project the user query into the fitted TF-IDF vector space.
        query_vector = self.vectorizer.transform([tokens_str])

        # Compute cosine similarity between the query vector and every FAQ vector.
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        best_index = int(similarities.argmax())
        raw_score = float(similarities[best_index])
        # Guard against tiny floating-point overshoot (e.g., 1.0000000000000002).
        best_score = round(max(0.0, min(1.0, raw_score)), 4)

        if best_score < self.threshold:
            return {
                "matched": False,
                "reply": self.fallback_message,
                "matched_question": None,
                "category": None,
                "score": best_score,
                "tokens": tokens_str,
                "token_list": tokens_list,
                "faq": None,
            }

        best_faq = self.faqs[best_index]
        return {
            "matched": True,
            "reply": best_faq["answer"],
            "matched_question": best_faq["question"],
            "category": best_faq["category"],
            "score": best_score,
            "tokens": tokens_str,
            "token_list": tokens_list,
            "faq": best_faq,
        }

    def top_matches(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return the top K candidate FAQs with similarity scores (useful for learning/debugging)."""
        tokens_str = preprocess(query)
        if not tokens_str or self.tfidf_matrix is None:
            return []

        query_vector = self.vectorizer.transform([tokens_str])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        ranked_indices = similarities.argsort()[::-1][:top_k]

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            faq = self.faqs[int(idx)]
            score = round(max(0.0, min(1.0, float(similarities[int(idx)]))), 4)
            results.append(
                {
                    "id": faq["id"],
                    "question": faq["question"],
                    "category": faq["category"],
                    "score": score,
                }
            )
        return results


if __name__ == "__main__":
    # Quick standalone test to verify Modules 1-3 together.
    matcher = FAQMatcher()
    test_queries = [
        "I forgot my password, help me reset it",
        "Why are my notes not syncing?",
        "What is the weather in Tokyo today?",
    ]

    print(f"=== Module 3: FAQMatcher Demo ({len(matcher.faqs)} FAQs, threshold={matcher.threshold}) ===")
    for q in test_queries:
        res = matcher.match(q)
        print(f"\nQuery            : {q}")
        print(f"Tokens           : {res['tokens']}")
        print(f"Matched Question : {res['matched_question']}")
        print(f"Score            : {res['score']:.4f}")
        print(f"Reply            : {res['reply']}")
