from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import chromadb
from chromadb.config import Settings


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    source: str
    score: float


class ChromaStore:
    """
    A tiny wrapper around Chroma so the rest of the code stays simple.

    Conceptually:
    - A *collection* is like a table.
    - Each row has: id, document text, metadata (e.g., source filename), and an embedding vector.
    """

    def __init__(self, persist_dir: str = "chroma_db", collection_name: str = "club_docs"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        # Disable anonymized telemetry to avoid noisy warnings and keep local runs simple.
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def upsert_texts(
        self,
        *,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict]] = None,
    ) -> None:
        if not (len(ids) == len(texts) == len(embeddings)):
            raise ValueError("ids, texts, embeddings must be the same length")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas must match ids length")

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(self, *, query_embedding: List[float], n_results: int = 5) -> List[RetrievedChunk]:
        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        out: List[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            source = ""
            if isinstance(meta, dict):
                source = str(meta.get("source", ""))
            out.append(RetrievedChunk(id=str(cid), text=str(doc), source=source, score=float(dist)))
        return out

    def count(self) -> int:
        return int(self._collection.count())


