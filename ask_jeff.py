from __future__ import annotations

from pathlib import Path
import json
import math
import time
from typing import List, Dict, Any

from openai import OpenAI

# Paths
BASE_DIR = Path(__file__).resolve().parent
BRAIN_PATH = BASE_DIR / "jeff_brain.jsonl"

client = OpenAI()

_BRAIN_CACHE: List[Dict[str, Any]] = []
_BRAIN_LAST_LOAD = 0.0
_BRAIN_RELOAD_SECONDS = 60.0


def _load_brain() -> List[Dict[str, Any]]:
    """Load Jeff's brain (JSONL embeddings file) with simple caching."""
    global _BRAIN_CACHE, _BRAIN_LAST_LOAD
    if _BRAIN_CACHE and (time.time() - _BRAIN_LAST_LOAD) < _BRAIN_RELOAD_SECONDS:
        return _BRAIN_CACHE

    records: List[Dict[str, Any]] = []
    if BRAIN_PATH.exists():
        with BRAIN_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    # Basic sanity check
                    if "text" in rec and "embedding" in rec:
                        records.append(rec)
                except Exception:
                    continue

    _BRAIN_CACHE = records
    _BRAIN_LAST_LOAD = time.time()
    return records


def _embed(text: str) -> List[float]:
    """Get an embedding vector for a single text string."""
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=[text],
    )
    return resp.data[0].embedding


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _retrieve_context(question: str, k: int = 6, min_score: float = 0.15) -> List[Dict[str, Any]]:
    """Return top-k most similar chunks for the given question."""
    brain = _load_brain()
    if not brain:
        return []

    q_emb = _embed(question)
    scored: List[tuple[float, Dict[str, Any]]] = []

    for rec in brain:
        emb = rec.get("embedding")
        if not isinstance(emb, list):
            continue
        score = _cosine_similarity(q_emb, emb)
        scored.append((score, rec))

    scored.sort(key=lambda t: t[0], reverse=True)
    top = [rec for score, rec in scored[:k] if score >= min_score]
    return top


def _build_context_snippet(chunks: List[Dict[str, Any]]) -> str:
    if not chunks:
        return ""
    lines = []
    for i, rec in enumerate(chunks, start=1):
        text = rec.get("text", "").strip()
        if not text:
            continue
        lines.append(f"{i}. {text}")
    return "\n".join(lines)


def answer_question(question: str) -> str:
    """Main entry point used by jeff_api.py.

    Always answers the question directly in Jeff's style.
    Never replies with: "Hey, what's your question" or similar.
    """
    q = (question or "").strip()
    if not q:
        # Only use this if literally no question text was passed through.
        return (
            "You haven't actually asked a question yet. "
            "Type something specific about life insurance, DPA, or a case, "
            "and I'll walk you through it like we're reviewing a file together."
        )

    # Retrieve relevant context from Jeff's brain (if available)
    chunks = _retrieve_context(q)
    context_snippet = _build_context_snippet(chunks)

    system_prompt = (
        "You are an AI version of Jeff Cait, a seasoned Canadian life insurance and wealth strategist.\n"
        "Tone: very friendly, casual, sometimes a bit sarcastic, but always clear and respectful.\n"
        "You speak like you're talking to another advisor or an intelligent client over coffee.\n"
        "Your job is to answer the user's question directly and concretely.\n"
        "DO NOT ask them what their question is — they already asked.\n"
        "DO NOT reply with generic prompts like 'Hey, shoot me your question' or 'Sure, what's your question'.\n"
        "If the retrieved context below is relevant, lean on it heavily.\n"
        "If it's missing or weak, still answer using your own expertise and reasonable assumptions.\n"
        "Use examples and simple math when helpful, and keep things practical."
    )

    if context_snippet:
        user_content = (
            "Here are some of your own past notes/transcripts that may be relevant:\n\n"
            f"{context_snippet}\n\n"
            "Now, in your Jeff style, answer this question clearly and directly:\n"
            f"{q}"
        )
    else:
        user_content = (
            "There is no extra context available right now.\n\n"
            "Still, in your Jeff style, answer this question clearly and directly:\n"
            f"{q}"
        )

    try:
        # Use Chat Completions for simplicity and stability
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.35,
        )
        answer = resp.choices[0].message.content or ""
        return answer.strip()
    except Exception as e:
        # Failsafe: don't expose internals, but let the caller know something went wrong.
        return (
            "Something glitched on my side while I was thinking this through. "
            "Try asking the question again in one or two clear sentences, "
            "and if it keeps failing Kevin can check the Jeff server logs. "
            f"(Internal hint: {e})"
        )
