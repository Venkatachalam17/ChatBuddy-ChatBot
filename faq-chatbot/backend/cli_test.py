"""Standalone CLI test script for Modules 1-3 (no web server required).

Use this tool to learn and debug how your FAQ matcher behaves:
for every question you type, it shows:
    1. Preprocessed tokens (output of Module 2: preprocessor.py)
    2. Matched FAQ question (output of Module 3: matcher.py)
    3. Cosine similarity score (0.0 to 1.0)
    4. Final bot reply (or fallback if below threshold)

Run from the faq-chatbot/ directory:
    python backend/cli_test.py

Optional custom threshold:
    python backend/cli_test.py --threshold 0.30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure sibling backend modules can be imported whether the user runs
# `python backend/cli_test.py` from faq-chatbot/ or from inside backend/.
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from matcher import DEFAULT_THRESHOLD, FAQMatcher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test the FAQ chatbot NLP pipeline (Modules 1-3) in the terminal."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum cosine similarity required to accept a match (default: {DEFAULT_THRESHOLD}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("Loading FAQ dataset and training TF-IDF vectorizer...")
    matcher = FAQMatcher(threshold=args.threshold)

    print("\n" + "=" * 64)
    print("  CloudNote FAQ Chatbot - CLI Test Mode (Modules 1-3)")
    print(f"  Loaded FAQs : {len(matcher.faqs)}")
    print(f"  Threshold   : {matcher.threshold:.2f}")
    print("  Type a question to test, or 'quit' / 'exit' to leave.")
    print("=" * 64 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting CLI test. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        result = matcher.match(user_input)
        matched_display = (
            result["matched_question"]
            if result["matched_question"] is not None
            else "None (below threshold - fallback triggered)"
        )
        score_percent = result["score"] * 100

        print("\n--- NLP Debug Details ---")
        print(f"Preprocessed tokens : {result['token_list']}")
        print(f"Tokens string       : '{result['tokens']}'")
        print(f"Matched FAQ         : {matched_display}")
        print(f"Similarity score    : {result['score']:.4f} ({score_percent:.1f}%)")
        print("-------------------------")
        print(f"Bot: {result['reply']}\n")


if __name__ == "__main__":
    main()
