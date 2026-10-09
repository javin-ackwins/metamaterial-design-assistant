"""
Step 3: Ingestion pipeline
--------------------------
Reads the research PDFs, cleans their text, splits it into chunks,
and attaches citation metadata (title, authors, year...) from the catalog.

Run from the project root (the folder that contains README.md):
    python src/ingestion/ingest.py

Output:
    data/processed/chunks.jsonl   -> one chunk per line, in JSON format
"""

import csv
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# Paths (built from this file's location, so the script works from anywhere)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"
CATALOG_PATH = PROJECT_ROOT / "data" / "papers_catalog.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "chunks.jsonl"

# ---------------------------------------------------------------------------
# Settings you can tune later (Step 6 - evaluation)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1000      # max characters per chunk (~150-200 words)
CHUNK_OVERLAP = 200    # characters shared between neighbouring chunks
MIN_PAGE_CHARS = 100   # pages with less text than this are skipped

# A line that is only a "References" / "Bibliography" heading (optionally numbered)
REFERENCE_HEADING = re.compile(
    r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited)\s*:?\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Load the catalog
# ---------------------------------------------------------------------------
def load_catalog(path):
    """Read papers_catalog.csv into a dictionary: filename -> metadata."""
    rows = None
    # Excel sometimes saves CSVs in a different encoding, so try both.
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, newline="", encoding=encoding) as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    if rows is None:
        raise ValueError(f"Could not read {path}. Save it as a UTF-8 CSV.")

    catalog = {}
    for row in rows:
        clean = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if clean.get("filename"):
            catalog[clean["filename"]] = clean
    return catalog


# ---------------------------------------------------------------------------
# 2. Load and clean the text of each PDF
# ---------------------------------------------------------------------------
def load_pages(pdf_path):
    """Return a list with the raw text of every page."""
    reader = PdfReader(pdf_path)
    return [page.extract_text() or "" for page in reader.pages]


def normalize(text):
    """Fix ligatures, soft hyphens and symbol codes from some PDF fonts."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = text.replace("/H20849", "(").replace("/H20850", ")")
    text = re.sub(r"/H\d{4,5}", " ", text)   # remove other unreadable symbol codes
    return text


def drop_references(pages):
    """Remove everything from the 'References' heading onwards.

    The reference list is mostly author names and journal titles, which would
    pollute search results. We only look in the later part of the paper, so a
    'References' word near the start is not mistaken for the heading.
    """
    start = len(pages) // 3
    for i in range(start, len(pages)):
        lines = pages[i].splitlines()
        for j, line in enumerate(lines):
            if REFERENCE_HEADING.match(line):
                return pages[:i] + ["\n".join(lines[:j])], True
    return pages, False


def find_repeated_lines(pages):
    """Find headers/footers: short lines that appear on many pages
    (journal name, 'Contents lists available at ScienceDirect', etc.)."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for page in pages:
        lines = {line.strip() for line in page.splitlines() if 0 < len(line.strip()) < 100}
        counts.update(lines)
    threshold = max(3, len(pages) // 2)
    return {line for line, n in counts.items() if n >= threshold}


def clean_page(text, repeated_lines):
    """Clean one page of text."""
    kept = []
    for line in text.splitlines():
        s = line.strip()
        if s in repeated_lines:            # header / footer
            continue
        if re.fullmatch(r"\d{1,4}", s):    # bare page number
            continue
        kept.append(s)
    text = "\n".join(kept)

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)    # "vibra-\ntion" -> "vibration"
    text = re.sub(r"\n{2,}", "\n\n", text)          # keep paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)    # single line breaks -> spaces
    text = re.sub(r"[ \t]+", " ", text)             # collapse extra spaces
    return text.strip()


# ---------------------------------------------------------------------------
# 3. Main pipeline
# ---------------------------------------------------------------------------
def main():
    catalog = load_catalog(CATALOG_PATH)
    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDFs and {len(catalog)} catalog rows.\n")

    # Check that the catalog and the PDF folder match
    pdf_names = {p.name for p in pdf_files}
    for name in sorted(pdf_names - catalog.keys()):
        print(f"  WARNING: '{name}' is not in the catalog (it will have no title/authors)")
    for name in sorted(catalog.keys() - pdf_names):
        print(f"  WARNING: catalog lists '{name}' but the PDF is missing")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Try to split at paragraphs first, then lines, then sentences, then words
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )

    all_chunks = []
    for pdf_path in pdf_files:
        meta = catalog.get(pdf_path.name, {})
        try:
            pages = [normalize(p) for p in load_pages(pdf_path)]
        except Exception as e:
            print(f"  FAILED  {pdf_path.name}: {e}")
            continue

        pages, found_refs = drop_references(pages)
        repeated = find_repeated_lines(pages)

        paper_chunks = 0
        for page_num, raw_text in enumerate(pages, start=1):
            text = clean_page(raw_text, repeated)
            if len(text) < MIN_PAGE_CHARS:
                continue
            for n, piece in enumerate(splitter.split_text(text)):
                all_chunks.append({
                    "chunk_id": f"{pdf_path.stem}_p{page_num}_c{n}",
                    "text": piece,
                    "source": pdf_path.name,
                    "title": meta.get("title", pdf_path.stem),
                    "authors": meta.get("authors", ""),
                    "year": meta.get("year", ""),
                    "journal": meta.get("source", ""),
                    "topic": meta.get("topic", ""),
                    "page": page_num,
                })
                paper_chunks += 1

        note = "" if found_refs else "   (no 'References' heading found - check this one)"
        print(f"  OK  {pdf_path.name}: {len(pages)} pages -> {paper_chunks} chunks{note}")

    # Save: one JSON object per line
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # Summary
    if not all_chunks:
        print("\nNo chunks were created. Check that your PDFs are in data/papers/.")
        return
    avg_len = sum(len(c["text"]) for c in all_chunks) / len(all_chunks)
    print(f"\nDone. {len(all_chunks)} chunks saved to {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Average chunk length: {avg_len:.0f} characters")

    # Show two random chunks so you can check the cleaning by eye
    random.seed(42)
    for chunk in random.sample(all_chunks, k=min(2, len(all_chunks))):
        print("\n" + "-" * 70)
        print(f"{chunk['title']}  ({chunk['year']}), page {chunk['page']}")
        print("-" * 70)
        print(chunk["text"])


if __name__ == "__main__":
    main()