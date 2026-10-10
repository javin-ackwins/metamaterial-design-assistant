"""
Step 3: Ingestion pipeline
--------------------------
Reads the research PDFs, cleans their text, splits it into chunks,
and attaches citation metadata (title, authors, year...) from the catalog.

Run from the project root (the folder that contains README.md):
    python src/ingestion/ingest.py

Output:
    data/processed/chunks.jsonl        -> one chunk per line, in JSON format
    data/processed/word_repairs.txt    -> list of repaired words, for checking

Updated in Step 6.3:
  - headers that contain changing page numbers are now detected
  - words broken by lost ligatures ("frst" -> "first") are repaired
  - near-duplicate chunks within a paper are removed
  - text is read with PyMuPDF, which keeps the spaces between words
    (pypdf merged words in some PDFs: "dimensionalphononiccrystals")
  - square-root bars stored as ligature glyphs ("ffiffiffi") are removed
"""

import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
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
PDF_READER = "pymupdf"  # "pymupdf" (keeps word spacing) or "pypdf" (original reader)
CHUNK_SIZE = 1000      # max characters per chunk (~150-200 words)
CHUNK_OVERLAP = 200    # characters shared between neighbouring chunks
MIN_PAGE_CHARS = 100   # pages with less text than this are skipped

# Step 6.3 cleaning switches (set to False to measure each fix separately)
REPAIR_WORDS = True        # fix words broken by lost ligatures ("frst" -> "first")
DEDUPLICATE = True         # remove near-duplicate chunks within a paper
DUPLICATE_THRESHOLD = 0.8  # word-overlap above which two chunks count as duplicates
REPAIRS_PATH = OUTPUT_DIR / "word_repairs.txt"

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
    if PDF_READER == "pymupdf":
        import pymupdf  # pip install pymupdf
        with pymupdf.open(pdf_path) as doc:
            return [page.get_text() for page in doc]
    reader = PdfReader(pdf_path)
    return [page.extract_text() or "" for page in reader.pages]


def normalize(text):
    """Fix ligatures (e.g. 'ﬁ' -> 'fi') and remove invisible soft hyphens."""
    # Some PDFs draw the bar of a square root with repeated ligature glyphs
    # ("ﬃﬃﬃ"). Real words never contain two ligatures in a row, so remove
    # these runs before they turn into "ffiffiffi" below.
    text = re.sub(r"[\ufb00-\ufb06]{2,}", " ", text)
    text = unicodedata.normalize("NFKC", text)
    return text.replace("\u00ad", "")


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
            # Also catch letter-spaced headings like "R E F E R E N C E S"
            if REFERENCE_HEADING.match(line) or REFERENCE_HEADING.match(line.replace(" ", "")):
                return pages[:i] + ["\n".join(lines[:j])], True
    return pages, False


def header_key(line):
    """Replace numbers with '#', so '130 S. Taniker / IJSS' and
    '131 S. Taniker / IJSS' count as the same repeated header."""
    return re.sub(r"\d+", "#", line.strip())


def find_repeated_lines(pages):
    """Find headers/footers: short lines that appear on many pages
    (journal name, 'Contents lists available at ScienceDirect', etc.).
    Returns their header keys (numbers replaced by '#')."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for page in pages:
        keys = {header_key(line) for line in page.splitlines() if 0 < len(line.strip()) < 100}
        counts.update(keys)
    threshold = max(3, len(pages) // 2)
    return {key for key, n in counts.items() if n >= threshold}


def clean_page(text, repeated_lines):
    """Clean one page of text."""
    kept = []
    for line in text.splitlines():
        s = line.strip()
        if header_key(s) in repeated_lines:   # header / footer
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
# 3. Repair words broken by lost ligatures (Step 6.3)
# ---------------------------------------------------------------------------
# A lost ligature usually leaves only its "f": "fi" -> "f", "ff" -> "f", "ffi" -> "f".
# So we try re-inserting the missing letters after each "f".
MISSING_AFTER_F = ["i", "l", "f", "fi", "fl"]
WORD = re.compile(r"[A-Za-z]+")


def build_repair_map(pages_by_paper, max_rare_df=2, min_fix_df=5):
    """Use the corpus itself as a dictionary.

    df[word] = number of papers that contain the word. A word found in at most
    `max_rare_df` papers is repaired if re-inserting the letters of a lost
    ligature after an "f" ("frst" -> "first", "efective" -> "effective"), or
    turning a leading "t" into "th" ("te" -> "the"), gives a word found in at
    least `min_fix_df` papers.

    The "th" repair is kept separately and only applied to capitalised words,
    because the broken "Th" ligature appears at sentence starts ("Te", "Tis"),
    and this avoids turning real words like "tree" into "three".
    """
    df = Counter()
    for pages in pages_by_paper.values():
        df.update({w.lower() for page in pages for w in WORD.findall(page)})

    repairs, th_repairs = {}, {}
    for word, n in df.items():
        if n > max_rare_df or len(word) < 2:
            continue
        candidates = [word[:i + 1] + extra + word[i + 1:]
                      for i, ch in enumerate(word) if ch == "f"
                      for extra in MISSING_AFTER_F]
        if candidates:
            best = max(candidates, key=lambda c: df.get(c, 0))
            if df.get(best, 0) >= min_fix_df:
                repairs[word] = best
                continue
        if word.startswith("t") and df.get("th" + word[1:], 0) >= min_fix_df:
            th_repairs[word] = "th" + word[1:]
    return repairs, th_repairs, df


def apply_repairs(text, repairs, th_repairs):
    def fix(match):
        word = match.group(0)
        new = repairs.get(word.lower())
        if new is None and word[0].isupper():
            new = th_repairs.get(word.lower())
        if new is None:
            return word
        return new.capitalize() if word[0].isupper() else new
    return WORD.sub(fix, text)


# ---------------------------------------------------------------------------
# 4. Remove near-duplicate chunks (Step 6.3)
# ---------------------------------------------------------------------------
def shingles(text, size=5):
    words = text.lower().split()
    return {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def is_duplicate(text, kept_shingles):
    """True if `text` overlaps strongly with a chunk already kept from this paper."""
    s = shingles(text)
    for other in kept_shingles:
        overlap = len(s & other) / len(s | other)
        if overlap >= DUPLICATE_THRESHOLD:
            return True
    return False


# ---------------------------------------------------------------------------
# 5. Main pipeline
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

    # Load every paper first: the word repair needs the whole corpus
    pages_by_paper = {}
    for pdf_path in pdf_files:
        try:
            pages_by_paper[pdf_path] = [normalize(p) for p in load_pages(pdf_path)]
        except Exception as e:
            print(f"  FAILED  {pdf_path.name}: {e}")

    repairs, th_repairs = {}, {}
    if REPAIR_WORDS:
        repairs, th_repairs, df = build_repair_map(pages_by_paper)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(REPAIRS_PATH, "w", encoding="utf-8") as f:
            for word, new in sorted(repairs.items()):
                f.write(f"{word} -> {new}\n")
            for word, new in sorted(th_repairs.items()):
                f.write(f"{word.capitalize()} -> {new.capitalize()}   (capitalised only)\n")
        print(f"Word repair: {len(repairs) + len(th_repairs)} broken words found "
              f"(full list in {REPAIRS_PATH.relative_to(PROJECT_ROOT)})\n")

    all_chunks = []
    total_duplicates = 0
    for pdf_path, pages in pages_by_paper.items():
        meta = catalog.get(pdf_path.name, {})
        if repairs or th_repairs:
            pages = [apply_repairs(p, repairs, th_repairs) for p in pages]

        pages, found_refs = drop_references(pages)
        repeated = find_repeated_lines(pages)

        paper_chunks, duplicates, kept_shingles = 0, 0, []
        for page_num, raw_text in enumerate(pages, start=1):
            text = clean_page(raw_text, repeated)
            if len(text) < MIN_PAGE_CHARS:
                continue
            for n, piece in enumerate(splitter.split_text(text)):
                if DEDUPLICATE:
                    if is_duplicate(piece, kept_shingles):
                        duplicates += 1
                        continue
                    kept_shingles.append(shingles(piece))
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
        total_duplicates += duplicates

        notes = []
        if duplicates:
            notes.append(f"{duplicates} duplicates removed")
        if not found_refs:
            notes.append("no 'References' heading found - check this one")
        note = f"   ({'; '.join(notes)})" if notes else ""
        print(f"  OK  {pdf_path.name}: {len(pages)} pages -> {paper_chunks} chunks{note}")

    if DEDUPLICATE:
        print(f"\nDuplicates removed in total: {total_duplicates}")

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
