import argparse
import os

from chroma_store import ChromaStore
from env_utils import load_env
from nvidia_utils import NvidiaClient


def main() -> None:
    """
    Small learning/debug tool:
    - Embed a question
    - Query Chroma
    - Print the top matching chunks (source + a snippet)
    """
    load_env()

    parser = argparse.ArgumentParser(description="Query local Chroma collection using NVIDIA embeddings.")
    parser.add_argument("question", help="Question to search for")
    parser.add_argument("--top_k", type=int, default=5, help="Number of chunks to retrieve")
    args = parser.parse_args()

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
    collection = os.getenv("CHROMA_COLLECTION", "club_docs")
    store = ChromaStore(persist_dir=persist_dir, collection_name=collection)

    count = store.count()
    print(f"Chroma collection='{collection}' persist_dir='{persist_dir}' count={count}")
    if count == 0:
        print("No chunks found. Run ingest_chroma.py first.")
        return

    nvidia = NvidiaClient()
    q_embed = nvidia.embed_texts([args.question])[0]
    hits = store.query(query_embedding=q_embed, n_results=args.top_k)

    print("\nTop matches:\n")
    for i, h in enumerate(hits, start=1):
        snippet = h.text.replace("\n", " ").strip()
        if len(snippet) > 280:
            snippet = snippet[:280] + "…"
        print(f"{i}. source={h.source}  score(distance)={h.score:.4f}")
        print(f"   {snippet}\n")


if __name__ == "__main__":
    main()




