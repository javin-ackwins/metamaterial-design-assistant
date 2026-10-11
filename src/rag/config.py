"""Shared settings for the RAG system (used by Steps 4, 5 and later)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "papers"

# Embedding model: small, fast on a laptop CPU, and strong at retrieval.
# You can try other models in Step 6 and compare results.
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# bge models search better when the *question* gets this prefix.
# The stored chunks (documents) do not get it.
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "

# LLM used to write answers (Step 5 onwards).
# Use the exact model name that worked for you in Step 1 (test_llm.py).
LLM_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "gemini-3.5-flash-lite"
# How many chunks the LLM reads for each question
TOP_K = 6

# Retrieval diversity (Step 6.3)
# Maximum chunks one paper may contribute to the results.
# None = no limit (the baseline behaviour).
MAX_PER_PAPER = 2
# How many candidates to fetch before applying the per-paper limit
CANDIDATES = 30
