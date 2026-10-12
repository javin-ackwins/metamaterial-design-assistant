"""
One-off clean-up before making the repository public: the agent evaluation logs
(data/eval/agent_runs/*.jsonl) contain the full paper excerpts returned by
search_papers. Keep only the citation lines ("Excerpt from (Author et al., year,
p. N), "Title":"), which is all the evaluation needs, and drop the copied text.

Run once from the project root:
    python notebooks/strip_excerpts.py
"""

import json
from pathlib import Path


def citations_only(text):
    return [line.rstrip(":") for line in text.splitlines() if line.startswith("Excerpt from (")]


for path in Path("data/eval/agent_runs").glob("*.jsonl"):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    changed = 0
    for row in rows:
        for call in row.get("tool_calls", []):
            if call["tool"] == "search_papers" and isinstance(call["result"], str):
                call["result"] = {"citations": citations_only(call["result"])}
                changed += 1
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{path.name}: stripped {changed} search results")
