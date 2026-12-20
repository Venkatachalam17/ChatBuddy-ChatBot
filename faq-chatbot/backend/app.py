"""Module 4: FastAPI Web Server for the FAQ Chatbot.

This module exposes our NLP matcher (Modules 1-3) over HTTP JSON endpoints so
any frontend—including our vanilla HTML/CSS/JS app—can talk to it.

Endpoints:
    GET  /api/health  -> Server status and loaded FAQ count
    GET  /api/faqs    -> List of all FAQs (used for quick-prompt starter chips)
    POST /api/chat    -> Match a user message and return reply, match, score, tokens

Run from the faq-chatbot/ directory:
    uvicorn backend.app:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .matcher import DEFAULT_THRESHOLD, FAQMatcher
except ImportError:
    from matcher import DEFAULT_THRESHOLD, FAQMatcher

# Single shared matcher instance so we load & vectorize FAQs once at startup
# instead of re-training on every incoming HTTP request.
_matcher: Optional[FAQMatcher] = None


def get_matcher() -> FAQMatcher:
    """Return the initialized FAQMatcher instance, creating it lazily if needed."""
    global _matcher
    if _matcher is None:
        _matcher = FAQMatcher(threshold=DEFAULT_THRESHOLD)
    return _matcher


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-load FAQs and fit the TF-IDF model when the server starts up."""
    matcher = get_matcher()
    print(f"[startup] Loaded {len(matcher.faqs)} FAQs (threshold={matcher.threshold}).")
    yield


app = FastAPI(
    title="FAQ Chatbot API",
    description="Modular NLTK + TF-IDF + Cosine Similarity FAQ Chatbot backend.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS (Cross-Origin Resource Sharing) so frontend/index.html can call
# http://127.0.0.1:8000 even when opened directly from disk (file://) or from
# another local dev server port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Schemas -------------------------------------------------------
# Pydantic validates incoming JSON payloads and documents outgoing responses
# automatically in Swagger UI (http://127.0.0.1:8000/docs).

class HealthResponse(BaseModel):
    status: str
    faq_count: int


class FAQItem(BaseModel):
    id: int
    question: str
    answer: str
    category: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's question.")


class ChatResponse(BaseModel):
    reply: str
    matched_question: Optional[str] = None
    score: float
    tokens: str


# --- Routes -----------------------------------------------------------------

@app.get("/", tags=["Info"])
def root() -> dict:
    """Friendly landing response pointing developers to health check and API docs."""
    return {
        "message": "FAQ Chatbot API is running.",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return server status and the number of FAQs loaded into the matcher."""
    matcher = get_matcher()
    return HealthResponse(status="ok", faq_count=len(matcher.faqs))


@app.get("/api/faqs", response_model=List[FAQItem], tags=["FAQs"])
def list_faqs() -> List[FAQItem]:
    """Return the structured FAQ list so the frontend can render starter chips."""
    matcher = get_matcher()
    return [FAQItem(**faq) for faq in matcher.faqs]


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
def chat(payload: ChatRequest) -> ChatResponse:
    """Accept a user message, run NLP matching, and return the best FAQ answer."""
    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    matcher = get_matcher()
    result = matcher.match(user_message)

    return ChatResponse(
        reply=result["reply"],
        matched_question=result["matched_question"],
        score=result["score"],
        tokens=result["tokens"],
    )
