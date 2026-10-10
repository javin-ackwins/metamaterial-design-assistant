"""
Diagnostic: find papers whose extracted text has lost its spaces
("Inthissubsection,weuseasupercell..."). Run from the project root:
    python notebooks/check_spacing.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
LONG_WORD = re.compile(r"[A-Za-z]{22,}")   # real English words are rarely 22+ letters

total, affected, example = defaultdict(int), defaultdict(int), {}
for line in open(CHUNKS, encoding="utf-8"):
    chunk = json.loads(line)
    total[chunk["source"]] += 1
    found = LONG_WORD.findall(chunk["text"])
    if found:
        affected[chunk["source"]] += 1
        example.setdefault(chunk["source"], found[0][:60])

print(f"{'paper':<70} {'chunks with merged words':>25}")
for source in sorted(total, key=lambda s: -affected[s] / total[s]):
    if affected[source]:
        share = affected[source] / total[source]
        print(f"{source:<70} {affected[source]:>4}/{total[source]:<4} ({share:.0%})")
        print(f"      e.g. {example[source]}")

overall = sum(affected.values()) / sum(total.values())
print(f"\nOverall: {sum(affected.values())} of {sum(total.values())} chunks ({overall:.0%})")
