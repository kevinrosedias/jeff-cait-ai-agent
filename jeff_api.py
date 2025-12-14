from pathlib import Path
import json
import re
import time
import os
from typing import Optional, List

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

from ask_jeff import answer_question

# ===== Paths & OpenAI client =====

BASE_DIR = Path(__file__).resolve().parent
BRAIN_PATH = BASE_DIR / "jeff_brain.jsonl"

client = OpenAI()  # uses OPENAI_API_KEY from environment

# ===== Environment config =====

# Password for teaching (set this via environment variable)
TEACH_PASSWORD = os.getenv("TEACH_PASSWORD", "")

# HeyGen config (set these via environment variables)
HEYGEN_API_KEY = os.getenv("HEYGEN_API_KEY", "")
HEYGEN_AVATAR_ID = os.getenv("HEYGEN_AVATAR_ID", "")
HEYGEN_VOICE_ID = os.getenv("HEYGEN_VOICE_ID", "")

# HeyGen v2 endpoints (per your request)
HEYGEN_CREATE_URL = "https://api.heygen.com/v2/video/generate"
HEYGEN_STATUS_URL = "https://api.heygen.com/v2/video_avatar/4c2e9214ef484dc2b8eb158fb41846c9"

HEYGEN_POLL_INTERVAL = 5       # seconds between status checks
HEYGEN_POLL_TIMEOUT = 600      # max seconds to wait for a video (10 minutes)

# ===== FastAPI app =====

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev: allow all; restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Pydantic models =====

class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


class TeachRequest(BaseModel):
    text: str
    password: str
    source: Optional[str] = None  # e.g., "trainer_console"


class TeachResponse(BaseModel):
    chunks_added: int


class AvatarChatRequest(BaseModel):
    question: str


class AvatarChatResponse(BaseModel):
    answer: str
    video_url: Optional[str] = None
    status: str
    detail: Optional[str] = None


# ===== Helpers for teaching (brain updates) =====

def clean_text(text: str) -> str:
    """
    Basic cleanup: collapse whitespace.
    """
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text: str, max_words: int = 900) -> List[str]:
    """
    Split long text into chunks of up to max_words words.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words).strip()
        if chunk:
            chunks.append(chunk)
        start = end

    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts using text-embedding-3-small.
    """
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in resp.data]


def add_training_text(raw_text: str, source_label: str = "manual_note") -> int:
    """
    Clean, chunk, embed, and append new text to jeff_brain.jsonl.
    Returns the number of chunks added.
    """
    cleaned = clean_text(raw_text)
    if not cleaned:
        return 0

    chunks = chunk_text(cleaned, max_words=900)
    if not chunks:
        return 0

    embeddings = embed_texts(chunks)
    ts = int(time.time())

    # Ensure brain file exists
    BRAIN_PATH.touch(exist_ok=True)

    with BRAIN_PATH.open("a", encoding="utf-8") as f_out:
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            record_id = f"{source_label}__{ts}__{i}"
            rec = {
                "id": record_id,
                "source_file": source_label,
                "chunk_index": i,
                "text": chunk,
                "embedding": emb,
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(chunks)


# ===== Helper for HeyGen video generation =====

def generate_heygen_video(script_text: str) -> Optional[str]:
    """
    Call HeyGen API to generate a talking avatar video from script_text.
    Returns a video_url (str) if successful, or None if it fails.

    NOTE:
    - Uses HEYGEN_CREATE_URL and HEYGEN_STATUS_URL defined above.
    """
    if not HEYGEN_API_KEY or not HEYGEN_AVATAR_ID:
        print("[HeyGen] Missing HEYGEN_API_KEY or HEYGEN_AVATAR_ID.")
        return None

    if not HEYGEN_CREATE_URL or not HEYGEN_STATUS_URL:
        print("[HeyGen] Missing HEYGEN_CREATE_URL or HEYGEN_STATUS_URL.")
        return None

    # ---- 1) Create video request ----
    headers = {
        # Most HeyGen examples use X-Api-Key for auth.
        "X-Api-Key": HEYGEN_API_KEY,
        "Content-Type": "application/json",
    }

    # Still using the simple "video_scripts" payload you had.
    # If HeyGen v2 requires "video_inputs" instead, this shape
    # will need to be updated to match their docs.
    payload = {
        "video_scripts": [
            {
                "avatar_id": HEYGEN_AVATAR_ID,
                **({"voice_id": HEYGEN_VOICE_ID} if HEYGEN_VOICE_ID else {}),
                "input_text": script_text,
            }
        ],
        "ratio": "16:9",
    }

    try:
        create_resp = requests.post(
            HEYGEN_CREATE_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        print("[HeyGen] Create response status:", create_resp.status_code)
        print("[HeyGen] Create response body:", create_resp.text)
        create_resp.raise_for_status()
    except Exception as e:
        print(f"[HeyGen] Error creating video: {e}")
        return None

    try:
        data = create_resp.json()
    except Exception as e:
        print(f"[HeyGen] Error parsing create response JSON: {e}")
        return None

    # Common pattern: data["data"]["video_id"]
    video_id = data.get("data", {}).get("video_id") or data.get("video_id")
    if not video_id:
        print(f"[HeyGen] No video_id in response JSON: {data}")
        return None

    # ---- 2) Poll for status ----
    start_time = time.time()
    while True:
        if time.time() - start_time > HEYGEN_POLL_TIMEOUT:
            print("[HeyGen] Polling timed out.")
            return None

        try:
            status_resp = requests.get(
                HEYGEN_STATUS_URL,
                headers=headers,
                params={"video_id": video_id},
                timeout=30,
            )
            print("[HeyGen] Status response status:", status_resp.status_code)
            print("[HeyGen] Status response body:", status_resp.text)
            status_resp.raise_for_status()
        except Exception as e:
            print(f"[HeyGen] Error checking video status: {e}")
            return None

        try:
            sdata = status_resp.json()
        except Exception as e:
            print(f"[HeyGen] Error parsing status JSON: {e}")
            return None

        status = sdata.get("data", {}).get("status") or sdata.get("status")

        if status == "completed":
            video_url = (
                sdata.get("data", {}).get("video_url")
                or sdata.get("video_url")
            )
            if not video_url:
                print(f"[HeyGen] Completed but no video_url in response: {sdata}")
                return None
            print("[HeyGen] Video URL:", video_url)
            return video_url

        if status in ("failed", "error"):
            print(f"[HeyGen] Video generation failed: {sdata}")
            return None

        time.sleep(HEYGEN_POLL_INTERVAL)


# ===== Endpoints =====

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Ask 'Jeff' a question and get a text answer.
    """
    answer = answer_question(req.question)
    return ChatResponse(answer=answer)


@app.post("/teach", response_model=TeachResponse)
def teach(req: TeachRequest):
    """
    Add new training text to Jeff's local brain.
    Protected by a password so only trusted people can teach.
    """
    if not TEACH_PASSWORD:
        raise HTTPException(status_code=500, detail="Teach password not configured on server.")

    if req.password != TEACH_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid password.")

    label = req.source or "trainer_console"
    chunks_added = add_training_text(req.text, source_label=label)
    return TeachResponse(chunks_added=chunks_added)


@app.post("/avatar_chat", response_model=AvatarChatResponse)
def avatar_chat(req: AvatarChatRequest):
    """
    Ask 'Jeff' a question and get:
    - text answer (from Jeff brain),
    - optional HeyGen video URL for that answer.
    """
    try:
        answer = answer_question(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")

    video_url = None
    detail = None

    if not HEYGEN_API_KEY or not HEYGEN_AVATAR_ID:
        detail = "HeyGen not configured (missing HEYGEN_API_KEY or HEYGEN_AVATAR_ID)."
    elif not HEYGEN_CREATE_URL or not HEYGEN_STATUS_URL:
        detail = "HeyGen URLs not configured."
    else:
        try:
            video_url = generate_heygen_video(answer)
            if not video_url:
                detail = "Video generation failed or timed out."
        except Exception as e:
            detail = f"Error while generating video: {e}"

    return AvatarChatResponse(
        answer=answer,
        video_url=video_url,
        status="ok",
        detail=detail,
    )
