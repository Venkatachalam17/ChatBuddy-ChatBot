"""Module 2: Text Preprocessing with NLTK.

Why do we preprocess text before matching?
Raw user questions vary in capitalization ("Password" vs "password"),
punctuation ("reset?" vs "reset"), filler words ("how", "do", "I", "the"),
and word forms ("cancelling" vs "cancel", "notes" vs "note").

By normalizing text into clean base-form tokens, our TF-IDF matcher can focus
on the *meaningful words* instead of treating minor wording differences as
completely unrelated strings.

You can test this module standalone from the project root:
    python backend/preprocessor.py
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# NLTK datasets required for tokenization, stopword filtering, and lemmatization.
# Note: NLTK 3.9+ uses 'punkt_tab' alongside 'punkt' for sentence/word tokenization.
REQUIRED_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]

# Negation words change the meaning of a question completely.
# For example: "notes syncing" vs "notes NOT syncing", or "NO credit card".
# Standard English stopword lists remove these, so we explicitly keep them.
NEGATION_WORDS: Set[str] = {
    "no",
    "nor",
    "not",
    "never",
    "none",
    "nothing",
    "neither",
    "nobody",
    "nowhere",
    "cannot",
}

# Expanding common English contractions before stripping punctuation preserves
# negations cleanly (e.g., "don't" -> "do not" instead of "dont" or "don t").
CONTRACTION_MAP = {
    r"\bcan't\b": "cannot",
    r"\bwon't\b": "will not",
    r"\bshan't\b": "shall not",
    r"\bain't\b": "is not",
    r"n't\b": " not",
}

# Module-level lemmatizer instance (lightweight and safe to reuse).
_lemmatizer = WordNetLemmatizer()


def ensure_nltk_data(quiet: bool = True) -> None:
    """Verify required NLTK datasets exist locally, downloading any missing ones.

    Calling this lazily keeps imports fast and handles first-time setup
    gracefully instead of crashing with a raw LookupError.
    """
    missing: List[str] = []
    for resource_path, package_name in REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            missing.append(package_name)

    if not missing:
        return

    for package_name in missing:
        try:
            downloaded = nltk.download(package_name, quiet=quiet)
            if not downloaded:
                raise RuntimeError(
                    f"NLTK could not download '{package_name}'. "
                    "Check your internet connection and retry."
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download required NLTK resource '{package_name}'. "
                f"Run: python -c \"import nltk; nltk.download('{package_name}')\"\n"
                f"Original error: {exc}"
            ) from exc


@lru_cache(maxsize=1)
def get_stopwords() -> Set[str]:
    """Return the English stopword set with important negation words preserved."""
    ensure_nltk_data()
    words = set(stopwords.words("english"))
    return words - NEGATION_WORDS


def clean_text(text: str) -> str:
    """Lowercase text, expand negation contractions, remove punctuation & extra spaces.

    Why this step matters:
    - Lowercasing ensures 'Password' and 'password' count as the same word.
    - Expanding contractions keeps 'not' visible after punctuation removal.
    - Removing punctuation prevents 'reset?' and 'reset' from becoming different tokens.
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Lowercase and normalize curly apostrophes to straight apostrophes.
    cleaned = text.lower().replace("’", "'")

    # Step 2: Expand contractions like "don't" -> "do not" so negations survive.
    for pattern, replacement in CONTRACTION_MAP.items():
        cleaned = re.sub(pattern, replacement, cleaned)

    # Step 3: Replace punctuation and symbols with spaces (keep letters and digits
    # so terms like "2fa" or "30" remain intact).
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)

    # Step 4: Collapse multiple whitespace characters into a single space.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def lemmatize_token(token: str) -> str:
    """Reduce a word to its dictionary base form (lemma) using WordNetLemmatizer.

    Why lemmatization instead of naive stemming?
    Lemmatization produces real words ('notes' -> 'note', 'syncing' -> 'sync')
    rather than chopped stems ('syncing' -> 'sync', 'privacy' -> 'privaci'),
    which makes tokens much easier for learners to inspect and understand.
    """
    noun_lemma = _lemmatizer.lemmatize(token, pos="n")
    if noun_lemma != token:
        return noun_lemma
    # If noun lemmatization did not change the word, try verb lemmatization
    # so action words like 'deleting' or 'syncing' map to 'delete' / 'sync'.
    return _lemmatizer.lemmatize(token, pos="v")


def tokenize_and_filter(text: str) -> List[str]:
    """Run the full NLP pipeline and return a list of cleaned, lemmatized tokens.

    Pipeline:
        1. clean_text()           -> lowercase, expand contractions, strip punctuation
        2. nltk.word_tokenize()   -> split cleaned string into individual word tokens
        3. stopword filtering     -> drop filler words while keeping negations
        4. lemmatize_token()      -> normalize plural/conjugated words to base forms
    """
    ensure_nltk_data()
    cleaned = clean_text(text)
    if not cleaned:
        return []

    raw_tokens = word_tokenize(cleaned)
    stop_words = get_stopwords()

    processed_tokens: List[str] = []
    for token in raw_tokens:
        # Filter out filler words (e.g., "how", "is", "the") while keeping negations.
        if token in stop_words:
            continue
        lemma = lemmatize_token(token)
        if lemma and lemma not in stop_words:
            processed_tokens.append(lemma)

    return processed_tokens


def preprocess(text: str) -> str:
    """Preprocess raw text and return a space-separated string of normalized tokens.

    scikit-learn's TfidfVectorizer expects string documents by default, so this
    function bridges Module 2 (NLTK preprocessing) and Module 3 (TF-IDF matching).
    """
    return " ".join(tokenize_and_filter(text))


if __name__ == "__main__":
    # Quick standalone demonstration so you can inspect Module 2 by itself.
    sample_queries = [
        "How do I reset my forgotten PASSWORD?!",
        "Why aren't my notes syncing across devices?",
        "Do you offer a free plan with NO credit card?",
    ]

    print("=== Module 2: Preprocessor Demo ===")
    for query in sample_queries:
        cleaned = clean_text(query)
        tokens = tokenize_and_filter(query)
        print(f"\nOriginal : {query}")
        print(f"Cleaned  : {cleaned}")
        print(f"Tokens   : {tokens}")
        print(f"Output   : '{preprocess(query)}'")
