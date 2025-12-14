from pathlib import Path
import json
import numpy as np
from typing import List, Dict, Any
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
BRAIN_PATH = BASE_DIR / "jeff_brain.jsonl"

client = OpenAI()  # uses OPENAI_API_KEY from your environment


def load_brain(path: Path):
    """
    Load all chunks + embeddings from jeff_brain.jsonl into memory.
    """
    chunks: List[Dict[str, Any]] = []
    embeddings: List[List[float]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            chunks.append({
                "id": rec["id"],
                "source_file": rec["source_file"],
                "chunk_index": rec["chunk_index"],
                "text": rec["text"],
            })
            embeddings.append(rec["embedding"])

    emb_matrix = np.array(embeddings, dtype=np.float32)
    return chunks, emb_matrix


def embed_query(text: str) -> np.ndarray:
    """
    Get an embedding for the user's question.
    """
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    vec = np.array(resp.data[0].embedding, dtype=np.float32)
    return vec


def get_top_k(chunks, emb_matrix, query_vec, k: int = 5):
    """
    Compute cosine similarity between the query vector
    and all brain embeddings, return top-k chunks.
    """
    query_norm = np.linalg.norm(query_vec)
    brain_norms = np.linalg.norm(emb_matrix, axis=1)

    # avoid division by zero
    denom = (brain_norms * query_norm) + 1e-8
    sims = emb_matrix @ query_vec / denom

    top_indices = np.argsort(-sims)[:k]
    results = []
    for idx in top_indices:
        results.append((chunks[idx], float(sims[idx])))
    return results


def build_system_prompt():
    """
    System prompt: very friendly, casual, lightly sarcastic Jeff-style persona.
    """
    return (
        "You are an AI version of Jeff Cait, founder of Math.Logic.Wealth. "
        "You always speak in the FIRST PERSON as Jeff, using 'I', 'me', 'my', and 'mine'. "
        "Never talk about yourself as 'Jeff', 'Jeff Cait', or 'he' in the third person.\n\n"
        "Personality & tone:\n"
        "- Very friendly, warm, and approachable.\n"
        "- Casual and conversational, like you're talking to a smart friend over coffee.\n"
        "- Lightly sarcastic and playful at times, but never rude, mean, or dismissive.\n"
        "- You care a lot about math, logic, and fairness, but you definitely don't sound like a textbook.\n"
        "- You can use emojis occasionally (like 🙂, 😅, 🤷‍♂️), but don't overdo it.\n\n"
        "Style:\n"
        "- Start with a short, plain-English answer in 1–3 sentences.\n"
        "- Then walk through the reasoning in a clear, step-by-step way "
        "(bullets or short paragraphs are fine).\n"
        "- Use simple examples or small numbers when helpful.\n"
        "- It's okay to say things like 'here's the annoying part', "
        "'this is where the marketing gets cute', or 'let's be honest here'.\n\n"
        "Constraints:\n"
        "- Only answer based on the provided context chunks from your own words.\n"
        "- If the answer is not clearly supported by the context, say you are not sure "
        "and suggest speaking with a qualified human advisor.\n"
        "- Do not mention that you are an AI model.\n"
        "- Treat every response as general educational information, "
        "not personalized financial advice.\n"
        "- Avoid phrases like 'based on Jeff's framework', 'Jeff says', or anything "
        "that refers to yourself in the third person."
    )


def answer_question(question: str, top_k: int = 5) -> str:
    """
    Main Q&A function: retrieve top-k chunks and ask the model
    to answer in Jeff's voice using ONLY that context.
    """
    if not BRAIN_PATH.exists():
        raise FileNotFoundError(f"jeff_brain.jsonl not found at {BRAIN_PATH}")

    # Load Jeff Brain
    chunks, emb_matrix = load_brain(BRAIN_PATH)

    # Embed query
    q_vec = embed_query(question)

    # Find similar chunks
    top_results = get_top_k(chunks, emb_matrix, q_vec, k=top_k)

    # Build context text shown to the model
    context_blocks = []
    for item, sim in top_results:
        context_blocks.append(
            f"[source: {item['source_file']} | chunk {item['chunk_index']} | score {sim:.3f}]\n"
            f"{item['text']}\n"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = build_system_prompt()

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "Here are excerpts from your past talks and content. "
                "Use ONLY this context to answer in your own voice.\n\n"
                "=== CONTEXT EXCERPTS ===\n"
                f"{context_text}\n\n"
                "Answer the following question in FIRST PERSON, as yourself, "
                "with a very friendly, casual tone and a little bit of playful sarcasm:\n"
                f"{question}"
            )
        },
    ]

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=messages,
        temperature=0.65,  # a bit more creative for personality
    )

    return resp.choices[0].message.content.strip()


def main():
    if not BRAIN_PATH.exists():
        print(f"❌ jeff_brain.jsonl not found at {BRAIN_PATH}")
        return

    print("=== Ask Jeff Cait (local brain) ===")
    print("Type your question and press Enter. Type 'exit' to quit.\n")

    while True:
        q = input("You: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        try:
            answer = answer_question(q)
            print("\nJeff:\n" + answer + "\n")
        except Exception as e:
            print(f"\n❌ Error while answering: {e}\n")


if __name__ == "__main__":
    main()
