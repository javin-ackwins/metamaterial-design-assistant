"""
Step 6.2: Evaluate retrieval
----------------------------
For every answerable question in data/eval/eval_set.csv, runs the search and
checks whether the papers you marked as correct were found.

Run from the project root:
    python -m src.eval.eval_retrieval --label baseline
    python -m src.eval.eval_retrieval --label max2 --max-per-paper 2

Metrics (all at k = number of chunks retrieved):
  Hit@3 / Hit@k  - % of questions where a correct paper appears in the top 3 / top k
  MRR            - Mean Reciprocal Rank: 1.0 if a correct paper is always ranked 1st,
                   0.5 if usually 2nd, ... (rewards ranking correct papers higher)
  Recall         - % of all the correct papers (per question) that were found
  Papers/query   - average number of different papers in the top k (diversity)

Each run is added as one row to data/eval/experiments.csv, so you can
compare experiments side by side.
"""

import argparse
import csv
from datetime import datetime

from src.rag.config import EMBEDDING_MODEL, MAX_PER_PAPER, PROJECT_ROOT, TOP_K
from src.rag.retriever import search

EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "eval_set.csv"
CATALOG_PATH = PROJECT_ROOT / "data" / "papers_catalog.csv"
LOG_PATH = PROJECT_ROOT / "data" / "eval" / "experiments.csv"


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, newline="", encoding=encoding) as f:
                return [
                    {k.strip(): (v or "").strip() for k, v in row.items() if k}
                    for row in csv.DictReader(f)
                ]
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not read {path}. Save it as a UTF-8 CSV.")


def load_eval_set():
    rows = read_csv(EVAL_PATH)
    known_files = {r["filename"] for r in read_csv(CATALOG_PATH)}

    questions = []
    for row in rows:
        expected = [s.strip() for s in row["expected_sources"].split(";") if s.strip()]
        if [s.upper() for s in expected] == ["NONE"]:
            expected = []                     # unanswerable question
        for name in expected:
            if name not in known_files:
                print(f"  WARNING: question {row['id']}: '{name}' is not in the catalog (check spelling)")
        questions.append({**row, "expected": expected})
    return questions


def evaluate(questions, k, max_per_paper):
    results = []
    for q in questions:
        hits = search(q["question"], k=k, max_per_paper=max_per_paper)
        retrieved = [h["source"] for h in hits]
        expected = set(q["expected"])

        # rank (1-based) of the first chunk that comes from a correct paper
        first_rank = next((i for i, src in enumerate(retrieved, 1) if src in expected), None)
        found = expected & set(retrieved)

        results.append({
            "id": q["id"],
            "question": q["question"],
            "first_rank": first_rank,
            "recall": len(found) / len(expected),
            "unique_papers": len(set(retrieved)),
            "retrieved": retrieved,
            "missed": sorted(expected - found),
        })
    return results


def summarize(results, k):
    n = len(results)
    return {
        "hit@3": sum(r["first_rank"] is not None and r["first_rank"] <= 3 for r in results) / n,
        f"hit@{k}": sum(r["first_rank"] is not None for r in results) / n,
        "mrr": sum(1 / r["first_rank"] for r in results if r["first_rank"]) / n,
        "recall": sum(r["recall"] for r in results) / n,
        "papers_per_query": sum(r["unique_papers"] for r in results) / n,
    }


LOG_HEADER = ["date", "label", "embedding_model", "k", "questions",
              "hit@3", "hit@k", "mrr", "recall", "papers_per_query", "max_per_paper"]


def log_experiment(label, k, n, metrics, max_per_paper):
    # Older logs lack the max_per_paper column: rewrite them with the new header
    if LOG_PATH.exists():
        with open(LOG_PATH, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if rows and rows[0] != LOG_HEADER:
            with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(LOG_HEADER)
                for row in rows[1:]:
                    writer.writerow(row + ["none"] * (len(LOG_HEADER) - len(row)))

    new_file = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(LOG_HEADER)
        values = list(metrics.values())
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), label, EMBEDDING_MODEL, k, n]
                        + [f"{v:.3f}" for v in values] + [max_per_paper or "none"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="short name for this experiment, e.g. baseline")
    parser.add_argument("--k", type=int, default=TOP_K, help="number of chunks to retrieve")
    parser.add_argument("--max-per-paper", type=int, default=MAX_PER_PAPER,
                        help="max chunks per paper (0 = no limit; default from config.py)")
    args = parser.parse_args()

    questions = load_eval_set()
    answerable = [q for q in questions if q["expected"]]
    print(f"{len(questions)} questions loaded: {len(answerable)} answerable, "
          f"{len(questions) - len(answerable)} unanswerable (skipped here, used in Step 6.4).\n")

    results = evaluate(answerable, args.k, args.max_per_paper)

    # Per-question details
    for r in results:
        rank = f"rank {r['first_rank']}" if r["first_rank"] else "MISSED"
        print(f"  [{r['id']:>3}] {rank:<8} recall {r['recall']:.0%}  {r['question'][:70]}")
        if r["missed"]:
            print(f"         not found: {', '.join(r['missed'])}")

    metrics = summarize(results, args.k)
    print(f"\nResults for '{args.label}' (k={args.k}, max per paper: "
          f"{args.max_per_paper or 'no limit'}, {len(results)} questions):")
    for name, value in metrics.items():
        shown = f"{value:.2f}" if name == "papers_per_query" else f"{value:.1%}" if name != "mrr" else f"{value:.3f}"
        print(f"  {name:<17} {shown}")

    log_experiment(args.label, args.k, len(results), metrics, args.max_per_paper)
    print(f"\nLogged to {LOG_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
