# server.py — Week 14: a model server for a Hugging Face text model
#
# Run with:   uvicorn server:app --port 8000
# Then open:  http://127.0.0.1:8000/docs      (or run: python test_server.py)
#
# The iris server wrapped a model small enough to ignore. This one wraps
# DistilBERT, the sentiment model from Week 13, and has two jobs:
#
#   /predict   many reviews in, one probability per review out
#   /explain   one review in, the effect of each word on the answer out
#
# The first run downloads the model (about 270 MB) and caches it.
import time
from typing import Annotated

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# Limits the server enforces. A public endpoint that accepts any amount of text
# can be made to run for minutes by one request, so the contract says how much
# it will take and rejects the rest with a 422.
MAX_TEXTS = 64            # reviews per /predict request
MAX_CHARS = 5000          # characters per review
MAX_TOKENS = 512          # what the model can read; longer reviews are cut
MAX_WORDS_EXPLAINED = 80  # /explain tests this many words, from the start

app = FastAPI(title="Review Sentiment Server")

# LOAD ONCE, at startup. Loading takes a few seconds; a prediction takes a few
# hundredths of one. Loading inside an endpoint would add the first to the
# second on every request.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
POSITIVE = model.config.label2id["POSITIVE"]

Review = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                          max_length=MAX_CHARS)]


# ------------------------------------------------------------ the contract
class Reviews(BaseModel):
    """REQUEST for /predict: a list of reviews."""
    texts: list[Review] = Field(min_length=1, max_length=MAX_TEXTS)


class Score(BaseModel):
    label: str               # "positive" or "negative"
    p_positive: float        # the number the label was read from
    truncated: bool          # True if the model read only part of the review


class Scores(BaseModel):
    """RESPONSE for /predict. One Score per review, in the order sent.
    `seconds` is the model's time, so a client can tell a slow model from a
    slow network."""
    seconds: float
    results: list[Score]


class OneReview(BaseModel):
    """REQUEST for /explain: a single review."""
    text: Review


class WordEffect(BaseModel):
    word: str
    effect: float | None     # None for words beyond MAX_WORDS_EXPLAINED


class Explanation(BaseModel):
    """RESPONSE for /explain. `effect` is how far the model's score moves
    toward negative when that one word is removed. Above zero: the word pushed
    the answer toward positive. Below zero: toward negative.

    The score is the log-odds of positive, not the probability. A probability
    of 0.999 barely moves whatever is removed, so effects measured on it would
    all look like zero for the reviews the model is most sure about."""
    label: str
    p_positive: float
    truncated: bool
    words: list[WordEffect]
    words_explained: int
    seconds: float


# ------------------------------------------------------------ the model
def score(texts):
    """For each text: P(positive), the log-odds of positive, and whether the
    text was cut to fit."""
    probabilities, log_odds, truncated = [], [], []
    for i in range(0, len(texts), 16):                    # 16 at a time
        chunk = texts[i:i + 16]
        lengths = [len(ids) for ids in tokenizer(chunk)["input_ids"]]
        batch = tokenizer(chunk, truncation=True, max_length=MAX_TOKENS,
                          padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**batch).logits
        probabilities += torch.softmax(logits, dim=1)[:, POSITIVE].tolist()
        log_odds += (logits[:, POSITIVE] - logits[:, 1 - POSITIVE]).tolist()
        truncated += [n > MAX_TOKENS for n in lengths]
    return probabilities, log_odds, truncated


def name(p):
    return "positive" if p >= 0.5 else "negative"


# ------------------------------------------------------------ the endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/model-info")
def model_info():
    """What a client should tell its users about this model."""
    return {
        "model": MODEL_NAME,
        "task": "sentiment of English text: positive or negative",
        "trained_on": "SST-2: single sentences from movie reviews",
        "accuracy_note": "0.879 on 1,000 IMDB reviews in Week 13; it is "
                         "confident on most of the reviews it gets wrong",
        "limits": {
            "max_reviews_per_request": MAX_TEXTS,
            "max_characters_per_review": MAX_CHARS,
            "max_tokens_read": MAX_TOKENS,
            "max_words_explained": MAX_WORDS_EXPLAINED,
        },
        "not_for": [
            "text that is not English",
            "text with no opinion in it: the model still answers",
            "decisions about a person",
        ],
    }


@app.post("/predict", response_model=Scores)
def predict(request: Reviews):
    # An empty list, 65 reviews, or a review of 5,001 characters never reaches
    # this line. Pydantic answers 422 and says which rule was broken.
    start = time.perf_counter()
    probabilities, _, truncated = score(request.texts)
    return {
        "seconds": time.perf_counter() - start,
        "results": [{"label": name(p), "p_positive": p, "truncated": t}
                    for p, t in zip(probabilities, truncated)],
    }


@app.post("/explain", response_model=Explanation)
def explain(request: OneReview):
    """Remove one word at a time and score the review again.

    If the score falls when a word is taken out, that word was pushing the
    answer toward positive. This asks the model one question per word, which is
    why the server limits how many words it tests.
    """
    start = time.perf_counter()
    words = request.text.split()
    tested = min(len(words), MAX_WORDS_EXPLAINED)
    without = [" ".join(words[:i] + words[i + 1:]) or "." for i in range(tested)]

    probabilities, log_odds, truncated = score([request.text] + without)
    full = probabilities[0]
    effects = ([log_odds[0] - x for x in log_odds[1:]]
               + [None] * (len(words) - tested))

    return {
        "label": name(full),
        "p_positive": full,
        "truncated": truncated[0],
        "words": [{"word": w, "effect": e} for w, e in zip(words, effects)],
        "words_explained": tested,
        "seconds": time.perf_counter() - start,
    }
