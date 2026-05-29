from transformers import pipeline as hf_pipeline

_model = None

# Domain-specific signals relevant to debt/insurance collection calls
_DOMAIN_KEYWORDS = {
    "distressed": [
        "lost job", "laid off", "unemployed", "can't pay", "cannot pay",
        "no money", "struggling", "struggle", "hardship", "can't afford",
        "cannot afford", "fired", "tight", "broke", "difficult",
    ],
    "cooperative": [
        "yes i can", "i'll pay", "i can pay", "that works", "sounds good",
        "thank you", "appreciate", "i agree", "sure", "of course",
        "no problem", "understood", "okay",
    ],
    "frustrated": [
        "stop calling", "already paid", "not fair", "ridiculous",
        "leave me alone", "harassment", "why do you keep", "told you already",
    ],
}


def _get_model():
    global _model
    if _model is None:
        _model = hf_pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
            max_length=512,
        )
    return _model


def _domain_label(text: str) -> str | None:
    lower = text.lower()
    for label, keywords in _DOMAIN_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return label
    return None


def analyze(messages: list) -> dict:
    user_msgs = [
        m["content"] for m in messages
        if m["role"] == "user" and isinstance(m.get("content"), str)
    ]

    if not user_msgs:
        return {"overall": "neutral", "score": 0.5, "domain_label": None, "turns": []}

    recent = user_msgs[-5:]
    results = _get_model()(recent)

    turns = []
    domain_hits = []

    for text, r in zip(recent, results):
        domain = _domain_label(text)
        if domain:
            domain_hits.append(domain)
        turns.append({
            "text": text[:120],
            "sentiment": r["label"].lower(),
            "score": round(r["score"], 3),
            "domain_label": domain,
        })

    # Normalize to 0–1 where 1 = positive
    scores = [
        r["score"] if r["label"] == "POSITIVE" else 1 - r["score"]
        for r in results
    ]
    avg = sum(scores) / len(scores)

    if avg >= 0.65:
        overall = "positive"
    elif avg <= 0.35:
        overall = "negative"
    else:
        overall = "neutral"

    return {
        "overall": overall,
        "score": round(avg, 3),
        "domain_label": domain_hits[-1] if domain_hits else None,
        "turns": turns,
    }
