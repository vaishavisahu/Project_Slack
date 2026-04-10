from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

from pypdf import PdfReader

from chroma_store import ChromaStore
from env_utils import load_env
from nvidia_utils import NvidiaClient


DOC_EXTS = {".pdf", ".txt", ".md"}


def iter_doc_files(root: Path) -> Iterator[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in DOC_EXTS:
            yield path


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        parts: List[str] = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                parts.append("")
        return "\n".join(parts)

    # .txt / .md
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, *, max_chars: int = 1200, overlap_chars: int = 150) -> List[str]:
    t = (text or "").strip()
    if not t:
        return []
    chunks: List[str] = []
    i = 0
    n = len(t)
    while i < n:
        j = min(n, i + max_chars)
        chunk = t[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j >= n:
            break
        i = max(0, j - overlap_chars)
    return chunks


def make_chunk_id(source: str, chunk_index: int, chunk_text: str) -> str:
    h = hashlib.sha256()
    h.update(source.encode("utf-8"))
    h.update(b"\n")
    h.update(str(chunk_index).encode("utf-8"))
    h.update(b"\n")
    h.update(chunk_text.encode("utf-8"))
    return h.hexdigest()[:24]


def batched(items: List[str], batch_size: int) -> Iterator[List[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_env()

    parser = argparse.ArgumentParser(description="Ingest docs into local Chroma DB using NVIDIA embeddings.")
    parser.add_argument("--docs_dir", default="/Users/vsahu/Downloads/SlackBot", help="Folder containing PDFs/txt/md")
    parser.add_argument("--persist_dir", default="chroma_db", help="Where Chroma stores its local database")
    parser.add_argument("--collection", default="club_docs", help="Chroma collection name")
    parser.add_argument("--max_chars", type=int, default=1200, help="Max chars per chunk")
    parser.add_argument("--overlap_chars", type=int, default=150, help="Overlap between chunks")
    parser.add_argument("--embed_batch", type=int, default=16, help="How many chunks to embed per API call")
    args = parser.parse_args()

    docs_root = Path(args.docs_dir).expanduser()
    if not docs_root.exists():
        raise RuntimeError(f"docs_dir does not exist: {docs_root}")

    store = ChromaStore(persist_dir=args.persist_dir, collection_name=args.collection)
    nvidia = NvidiaClient()

    logging.info("Docs folder: %s", docs_root)
    logging.info("Chroma persist dir: %s  collection: %s", args.persist_dir, args.collection)

    all_ids: List[str] = []
    all_texts: List[str] = []
    all_metas: List[Dict] = []

    files = list(iter_doc_files(docs_root))
    if not files:
        logging.warning("No docs found (pdf/txt/md) under %s", docs_root)
        return

    for fp in files:
        rel = str(fp.relative_to(docs_root))
        raw = read_text(fp)
        chunks = chunk_text(raw, max_chars=args.max_chars, overlap_chars=args.overlap_chars)
        logging.info("File: %s  chars=%d  chunks=%d", rel, len(raw), len(chunks))
        for idx, ch in enumerate(chunks):
            cid = make_chunk_id(rel, idx, ch)
            all_ids.append(cid)
            all_texts.append(ch)
            all_metas.append({"source": rel, "chunk_index": idx})

    logging.info("Total chunks to upsert: %d", len(all_texts))

    # Embed in batches to reduce API calls.
    start = 0
    while start < len(all_texts):
        end = min(len(all_texts), start + args.embed_batch)
        batch_texts = all_texts[start:end]
        batch_ids = all_ids[start:end]
        batch_metas = all_metas[start:end]

        embeddings = nvidia.embed_texts(batch_texts)
        store.upsert_texts(ids=batch_ids, texts=batch_texts, embeddings=embeddings, metadatas=batch_metas)

        logging.info("Upserted chunks %d..%d (store count now %d)", start, end - 1, store.count())
        start = end

    logging.info("Done. Chroma collection '%s' now has %d chunks.", args.collection, store.count())


if __name__ == "__main__":
    main()


