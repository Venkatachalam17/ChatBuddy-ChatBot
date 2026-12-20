# CloudNote FAQ Chatbot

A local FAQ chatbot that matches user questions to answers using NLTK text preprocessing, TF-IDF vectorization, and cosine similarity. It includes a FastAPI backend and a vanilla HTML, CSS, and JavaScript frontend.

## Features

- NLTK preprocessing with lowercasing, punctuation removal, stopword filtering, contraction expansion, and lemmatization
- TF-IDF matching with unigram and bigram support
- Cosine-similarity confidence threshold with a fallback response
- FastAPI JSON endpoints and interactive Swagger documentation
- Responsive chat interface with suggested FAQ prompts

## Project Structure

```text
faq-chatbot/
├── backend/
│   ├── app.py
│   ├── matcher.py
│   ├── preprocessor.py
│   ├── requirements.txt
│   └── data/
│       └── faqs.json
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── .gitignore
└── README.md
```

## Requirements

- Python 3.10 or newer
- Internet access for the first NLTK resource download

## Setup

Open a terminal in the `faq-chatbot` directory.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

If PowerShell blocks virtual environment activation, use:

```powershell
.venv\Scripts\activate.bat
```

## Run the Application

Start the backend from the `faq-chatbot` directory:

```powershell
uvicorn backend.app:app --reload --port 8000
```

Open `frontend/index.html` in a browser. The frontend expects the API at `http://127.0.0.1:8000`.

API documentation is available at `http://127.0.0.1:8000/docs`.

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Check server status and FAQ count |
| `GET` | `/api/faqs` | Get all FAQ entries |
| `POST` | `/api/chat` | Match a user message and return an answer |

Example chat request:

```json
{
  "message": "How do I reset my password?"
}
```

## How Matching Works

1. The FAQ questions and each user message are cleaned and normalized.
2. The FAQ questions are converted into TF-IDF vectors.
3. The user message is transformed with the same vectorizer.
4. Cosine similarity identifies the closest FAQ.
5. The configured similarity threshold determines whether an FAQ answer or a fallback response is returned.

## Updating FAQs

Edit `backend/data/faqs.json`. Each FAQ should follow this structure:

```json
{
  "id": 1,
  "question": "How do I reset my password?",
  "answer": "Click Forgot password on the sign-in page.",
  "category": "Account"
}
```

Restart the backend after changing the FAQ file.
