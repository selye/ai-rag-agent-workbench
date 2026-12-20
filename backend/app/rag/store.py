from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.config import settings
from app.rag.chunker import TextChunk


class ChineseAwareHashEmbedding(EmbeddingFunction[Documents]):
    """
    Lightweight, zero-download deterministic embedding using character 2-grams + word tokens.
    Works 100% offline for both Chinese and English, and can be swapped with OpenAI/BGE embeddings.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        normalized = text.lower().strip()
        # Extract English words/numbers and Chinese character unigrams + bigrams
        tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized)
        features: list[str] = list(tokens)
        cjk_chars = [t for t in tokens if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
        for i in range(len(cjk_chars) - 1):
            features.append(cjk_chars[i] + cjk_chars[i + 1])

        if not features:
            return vec

        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(doc) for doc in input]


class KnowledgeStore:
    """ChromaDB-backed persistent vector store with hybrid keyword boost."""

    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.embedding_fn = ChineseAwareHashEmbedding(dim=384)
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[TextChunk]) -> int:
        if not chunks:
            return 0
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "doc_name": c.doc_name,
                    "chunk_index": c.chunk_index,
                    "section": c.section,
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def list_documents(self) -> list[dict[str, Any]]:
        result = self.collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in result.get("metadatas") or []:
            name = str(meta.get("doc_name", "unknown"))
            counts[name] = counts.get(name, 0) + 1
        return [{"doc_name": name, "chunk_count": count} for name, count in sorted(counts.items())]

    def search(self, query: str, top_k: int = 4, min_score: float = 0.15) -> list[dict[str, Any]]:
        total = self.collection.count()
        if total == 0:
            return []

        fetch_k = min(total, max(top_k * 2, 6))
        raw = self.collection.query(
            query_texts=[query],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]
        ids = (raw.get("ids") or [[]])[0]

        query_terms = set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{2}", query.lower()))
        scored: list[dict[str, Any]] = []

        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            vector_score = max(0.0, 1.0 - float(dist))
            # Hybrid rerank: boost exact keyword overlap for enterprise terms
            doc_lower = doc.lower()
            keyword_hits = sum(1 for term in query_terms if term in doc_lower)
            keyword_boost = min(0.25, keyword_hits * 0.08)
            final_score = round(min(1.0, vector_score + keyword_boost), 4)

            if final_score < min_score:
                continue

            scored.append(
                {
                    "chunk_id": chunk_id,
                    "doc_name": meta.get("doc_name", ""),
                    "section": meta.get("section", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    "score": final_score,
                    "content": doc,
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


knowledge_store = KnowledgeStore()
