"""
Step 5: Question answering with RAG
-----------------------------------
1. Retrieve: find the most relevant chunks for the question (Step 4).
2. Augment:  put those chunks into a prompt as numbered excerpts.
3. Generate: the LLM writes an answer using only those excerpts,
             citing them as [1], [2], ...

Interactive test, run from the project root:
    python -m src.rag.qa
"""

import re
import time

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.rag.config import LLM_MODEL, MAX_PER_PAPER, PROJECT_ROOT, TOP_K
from src.rag.retriever import search

load_dotenv(PROJECT_ROOT / ".env")   # reads GOOGLE_API_KEY

# ---------------------------------------------------------------------------
# The prompt: instructions (system) + question and excerpts (human)
# ---------------------------------------------------------------------------
# The exact sentence the LLM must use when the papers don't contain the answer.
# Step 6.4 uses it to detect refusals.
REFUSAL = "I could not find this in the provided papers."

SYSTEM_PROMPT = f"""You are a research assistant for vibration metamaterials, \
phononic crystals and inertial amplification.

Rules:
- Answer ONLY using the numbered excerpts provided. Do not use outside knowledge.
- After every claim, cite the excerpt(s) it came from, like [1] or [2][4].
  Use separate brackets for each excerpt: write [2][4], not [2, 4].
- If the excerpts do not contain the answer, reply exactly:
  "{REFUSAL}"
- Never invent numbers, equations, or results that are not in the excerpts.
- Excerpts come from PDFs, so some equations may be garbled. Ignore garbled parts.
- Be clear and concise: 1-3 short paragraphs."""

HUMAN_PROMPT = """Excerpts:
{context}

Question: {question}"""

prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
)

_chain = None


def get_chain():
    """prompt | llm: the filled-in prompt is passed straight to the LLM."""
    global _chain
    if _chain is None:
        llm = ChatGoogleGenerativeAI(model=LLM_MODEL)
        _chain = prompt | llm
    return _chain


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def short_authors(authors):
    """'A; B; C' -> 'A et al.'"""
    names = [a.strip() for a in authors.split(";") if a.strip()]
    if not names:
        return "Unknown"
    return names[0] if len(names) == 1 else f"{names[0]} et al."


def format_context(hits):
    """Turn retrieved chunks into numbered excerpts for the prompt."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        header = f"[{i}] {hit['title']} ({short_authors(hit['authors'])}, {hit['year']}), page {hit['page']}"
        blocks.append(f"{header}\n{hit['text']}")
    return "\n\n".join(blocks)


def call_llm(inputs, retries=3):
    """Call the LLM, waiting and retrying if the server is busy."""
    for attempt in range(1, retries + 1):
        try:
            return get_chain().invoke(inputs).text
        except Exception as e:
            busy = any(code in str(e) for code in ("503", "UNAVAILABLE", "429"))
            if busy and attempt < retries:
                wait = 5 * attempt
                print(f"  (LLM busy, retrying in {wait} seconds...)")
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# Main function: reused by the agent (Step 8) and the API (Step 9)
# ---------------------------------------------------------------------------
def answer(question, k=TOP_K, max_per_paper=MAX_PER_PAPER):
    """Answer a question from the papers. Returns the answer and its sources."""
    hits = search(question, k=k, max_per_paper=max_per_paper)
    text = call_llm({"context": format_context(hits), "question": question})

    # Which excerpts did the answer actually cite? e.g. "[2]" or "[2][4]"
        # Matches [2], [2][4] and also [2, 4]
    cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", text)
             for n in re.findall(r"\d+", group)}

    # All retrieved chunks are kept (Step 6 evaluation needs them),
    # each marked with whether the answer cited it.
    sources = [
        {
            "n": i,
            "title": h["title"],
            "authors": short_authors(h["authors"]),
            "year": h["year"],
            "page": h["page"],
            "score": h["score"],
            "cited": i in cited,
            "source": h["source"],
            "text": h["text"],
        }
        for i, h in enumerate(hits, start=1)
    ]
    cleaned = text.strip().strip('"').lower().rstrip(".")
    refused = cleaned == REFUSAL.lower().rstrip(".")
    return {"question": question, "answer": text, "sources": sources, "refused": refused}


if __name__ == "__main__":
    print("Ask a question about your papers (or 'q' to quit).")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue
        result = answer(question)
        print("\nAnswer:\n" + result["answer"])
        # Show only cited sources; merge chunks that come from the same page
        cited_pages = {}
        for s in result["sources"]:
            if s["cited"]:
                key = (s["authors"], s["year"], s["title"], s["page"])
                cited_pages.setdefault(key, []).append(f"[{s['n']}]")

        print("\nSources:")
        if not cited_pages:
            print("  No sources cited.")
        for (authors, year, title, page), numbers in cited_pages.items():
            print(f"  {''.join(numbers)} {authors} ({year}), {title}, page {page}")
