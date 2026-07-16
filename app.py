import os
import re
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import streamlit as st
from dotenv import load_dotenv

try:
    import ollama
except Exception:
    ollama = None

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
LANGUAGE_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")

ENV_DATASET_PATH = os.getenv("CRICKET_DATASET_PATH")
DATASET_CANDIDATES = [
    Path(ENV_DATASET_PATH) if ENV_DATASET_PATH else None,
    Path(__file__).parent / "cricket.txt",
    Path(__file__).parent / "data" / "cricket_facts.txt",
]
DATASET_PATH = next((path for path in DATASET_CANDIDATES if path and path.exists()), Path(__file__).parent / "cricket.txt")


def check_ollama_health() -> bool:
    try:
        request = Request(f"{OLLAMA_BASE_URL}/api/tags", headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return response.getcode() == 200
    except (URLError, TimeoutError, OSError):
        return False


@st.cache_resource
def initialize_vector_db():
    if not DATASET_PATH.exists():
        return []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = [line.strip() for line in file if line.strip()]

    vector_db = []
    for chunk in dataset:
        if ollama is not None:
            try:
                embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
                vector_db.append((chunk, embedding))
                continue
            except Exception:
                pass
        vector_db.append((chunk, []))

    return vector_db


def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(x ** 2 for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0
    return dot_product / (norm_a * norm_b)


def fallback_similarity(query: str, chunk: str) -> float:
    query_tokens = {token.lower() for token in re.findall(r"[a-zA-Z]+", query)}
    chunk_tokens = {token.lower() for token in re.findall(r"[a-zA-Z]+", chunk)}

    if not query_tokens or not chunk_tokens:
        return 0.0

    overlap = query_tokens & chunk_tokens
    if not overlap:
        return 0.0

    return (len(overlap) * 2) / (len(query_tokens) + len(chunk_tokens))


def retrieve(query, vector_db, top_n=3):
    similarities = []
    query_embedding = None

    if ollama is not None:
        try:
            query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]
        except Exception:
            query_embedding = None

    for chunk, embedding in vector_db:
        if query_embedding and embedding:
            similarity = cosine_similarity(query_embedding, embedding)
        else:
            similarity = fallback_similarity(query, chunk)
        similarities.append((chunk, similarity))

    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_n]


def build_offline_answer(query: str, retrieved_knowledge):
    if not retrieved_knowledge:
        return "I could not find a relevant cricket fact for that question."

    top_chunk = retrieved_knowledge[0][0]
    lower_query = query.lower()

    if "difference" in lower_query and "odi" in lower_query and "t20" in lower_query:
        return (
            "An ODI match is played over 50 overs per side, while a T20 match is played over 20 overs per side. "
            "So T20 is shorter and faster, while ODI is a longer limited-overs format."
        )

    if "what is" in lower_query or "what" in lower_query:
        return top_chunk

    return top_chunk


st.set_page_config(page_title="Cricket GPT", layout="centered")
st.title("Cricket GPT")
st.write("Ask a cricket question and get a cricket answer from the local knowledge file.")

with st.spinner("Loading cricket knowledge..."):
    VECTOR_DB = initialize_vector_db()

if not VECTOR_DB:
    st.stop()

user_query = st.text_input("Ask a cricket question:", placeholder="Example: What is the difference between ODI and T20?")

if user_query:
    retrieved_knowledge = retrieve(user_query, VECTOR_DB)

    st.subheader("Retrieved context")
    for chunk, similarity in retrieved_knowledge:
        st.markdown(f"**Score:** `{similarity:.2f}`")
        st.markdown(f"{chunk}")
        st.markdown("---")

    response_placeholder = st.empty()
    final_answer = build_offline_answer(user_query, retrieved_knowledge)

    if ollama is not None and check_ollama_health():
        try:
            instruction_prompt = f"""You are a helpful cricket assistant.
Use only the following context to answer the question.
Do not invent new facts.

Context:
{chr(10).join([f'- {chunk}' for chunk, _ in retrieved_knowledge])}
"""

            stream = ollama.chat(
                model=LANGUAGE_MODEL,
                messages=[
                    {"role": "system", "content": instruction_prompt},
                    {"role": "user", "content": user_query},
                ],
                stream=True,
            )

            full_response = ""
            for chunk in stream:
                token = chunk["message"]["content"]
                full_response += token
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)
        except Exception:
            response_placeholder.markdown(final_answer)
    else:
        response_placeholder.markdown(final_answer)
