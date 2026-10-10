"""
Step 4 (updated in 6.3): Search the vector database
---------------------------------------------------
search(question, k) returns the k most relevant chunks for a question.
Optionally limits how many chunks a single paper may contribute
(MAX_PER_PAPER in config.py), so results cover more papers.

Interactive test, run from the project root:
    python -m src.rag.retriever
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.rag.config import (
    CANDIDATES, CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL,
    MAX_PER_PAPER, QUERY_PROMPT,
)

# Loaded once and then reused, because loading the model takes a few seconds
_model = None
_collection = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
        )
        try:
            _collection = client.get_collection(COLLECTION_NAME)
        except Exception:
            raise RuntimeError(
                "Vector database not found. Build it first: python -m src.rag.build_index"
            )
        built_with = (_collection.metadata or {}).get("embedding_model")
        if built_with and built_with != EMBEDDING_MODEL:
            raise RuntimeError(
                f"The database was built with '{built_with}' but config.py says "
                f"'{EMBEDDING_MODEL}'. Rebuild it: python -m src.rag.build_index"
            )
    return _collection


def search_raw(question, n):
    """Return the n closest chunks, with no per-paper limit."""
    query_embedding = get_model().encode(
        question, prompt=QUERY_PROMPT, normalize_embeddings=True
    )
    result = get_collection().query(
        query_embeddings=[query_embedding.tolist()], n_results=n
    )
    hits = []
    for text, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        # ChromaDB returns a distance (smaller = closer). For normalized
        # embeddings we convert it to cosine similarity (1 = identical meaning).
        hits.append({"text": text, **meta, "score": round(1 - distance / 2, 3)})
    return hits


def search(question, k=5, max_per_paper=MAX_PER_PAPER, candidates=CANDIDATES):
    """Return the k most relevant chunks, at most `max_per_paper` from each paper."""
    if not max_per_paper:
        return search_raw(question, k)

    hits, per_paper = [], {}
    for hit in search_raw(question, max(candidates, k)):
        if per_paper.get(hit["source"], 0) < max_per_paper:
            hits.append(hit)
            per_paper[hit["source"]] = per_paper.get(hit["source"], 0) + 1
        if len(hits) == k:
            break
    return hits


if __name__ == "__main__":
    print("Type a question (or 'q' to quit).")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue
        for rank, hit in enumerate(search(question, k=5), start=1):
            print(f"\n[{rank}] score {hit['score']:.3f} | {hit['title']} "
                  f"({hit['year']}), page {hit['page']}")
            preview = hit["text"][:300].replace("\n", " ")
            print(f"    {preview}...")
