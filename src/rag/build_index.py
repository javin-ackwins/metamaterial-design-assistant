"""
Step 4: Build the vector database
---------------------------------
Turns every chunk from Step 3 into an embedding (a list of 384 numbers that
captures its meaning) and stores it in ChromaDB together with its metadata.

Run from the project root:
    python -m src.rag.build_index

Re-run it whenever you change the papers, the cleaning, or the embedding model.
It deletes the old database and builds a fresh one.
"""

import json
import time

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.rag.config import CHROMA_DIR, CHUNKS_PATH, COLLECTION_NAME, EMBEDDING_MODEL
from src.rag.retriever import search

BATCH_SIZE = 500  # how many chunks to add to ChromaDB at once


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_metadata(chunk):
    """ChromaDB metadata must be simple values (text or numbers)."""
    year = chunk.get("year", "")
    return {
        "source": chunk["source"],
        "title": chunk["title"],
        "authors": chunk["authors"],
        "year": int(year) if str(year).isdigit() else 0,
        "journal": chunk["journal"],
        "topic": chunk["topic"],
        "page": int(chunk["page"]),
    }


def main():
    if not CHUNKS_PATH.exists():
        print(f"{CHUNKS_PATH} not found. Run Step 3 first: python src/ingestion/ingest.py")
        return

    chunks = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks.")

    # 1. Create embeddings (the first run downloads the model, ~130 MB)
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    start = time.time()
    embeddings = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,   # makes similarity scores easy to compare
    )
    print(f"Created {len(embeddings)} embeddings of size {embeddings.shape[1]} "
          f"in {time.time() - start:.0f} seconds.")

    # 2. Store them in ChromaDB (saved on disk in the chroma_db/ folder)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )
    try:
        client.delete_collection(COLLECTION_NAME)   # start fresh every time
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"embedding_model": EMBEDDING_MODEL}
    )

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i:i + BATCH_SIZE].tolist(),
            metadatas=[to_metadata(c) for c in batch],
        )
    print(f"Stored {collection.count()} chunks in {CHROMA_DIR.name}/")

    # 3. Quick sanity check
    question = "What is inertial amplification?"
    print(f"\nTest search: '{question}'")
    for r in search(question, k=3):
        print(f"  {r['score']:.3f}  {r['title']} ({r['year']}), page {r['page']}")


if __name__ == "__main__":
    main()