"""
RAG (Retrieval-Augmented Generation) entrypoint using LOCAL Chroma.

Pipeline:
1) Embed the user's question (NVIDIA embeddings)
2) Retrieve top-k relevant chunks from Chroma (vector similarity search)
3) Ask NVIDIA chat model to answer using ONLY those chunks as context
"""

import os

from chroma_store import ChromaStore
from env_utils import load_env
from nvidia_utils import NvidiaClient


def answer_question(question: str) -> str:
    question = (question or "").strip()
    if not question:
        return "Ask me a question after mentioning me, like: `@SmartestMember when is our next social?`"

    load_env()
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
    collection = os.getenv("CHROMA_COLLECTION", "club_docs")

    store = ChromaStore(persist_dir=persist_dir, collection_name=collection)
    if store.count() == 0:
        return (
            "I don't have any documents loaded yet.\n"
            "Run: `python3 ingest_chroma.py --docs_dir /Users/vsahu/Downloads/SlackBot`"
        )

    nvidia = NvidiaClient()
    q_embed = nvidia.embed_texts([question])[0]
    hits = store.query(query_embedding=q_embed, n_results=5)

    context_lines = []
    sources = []
    for i, h in enumerate(hits, start=1):
        sources.append(h.source)
        context_lines.append(f"[{i}] source={h.source}\n{h.text}")

    system = (
        "You are SmartestMember, a helpful resident expert for a club.\n"
        "Use ONLY the provided context snippets. If the answer is not in the context, say you don't know.\n"
        "Keep the answer concise and practical.\n"
    )
    user = (
        "Question:\n"
        f"{question}\n\n"
        "Context snippets:\n"
        + "\n\n".join(context_lines)
        + "\n\n"
        "Answer the question. If you cite something, refer to snippet numbers like [1], [2]."
    )

    answer = nvidia.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=450,
    )
    return answer



