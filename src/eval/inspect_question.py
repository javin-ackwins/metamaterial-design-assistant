"""
Step 6.3: Inspect one evaluation question
-----------------------------------------
Shows what the search returned for a question, and where the papers you
marked as correct actually ranked. Use it to understand WHY a question failed.

Run from the project root:
    python -m src.eval.inspect_question --id 12
"""

import argparse

from src.eval.eval_retrieval import load_eval_set
from src.rag.retriever import search_raw

DEPTH = 100   # how far down the ranking to look for the correct papers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True, help="question id from eval_set.csv")
    parser.add_argument("--show", type=int, default=8, help="how many top results to print")
    args = parser.parse_args()

    question = next((q for q in load_eval_set() if q["id"] == args.id), None)
    if question is None:
        print(f"No question with id {args.id}")
        return

    print(f"\nQuestion {question['id']}: {question['question']}")
    print(f"Expected: {', '.join(question['expected']) or 'NONE'}\n")

    hits = search_raw(question["question"], DEPTH)

    print(f"Top {args.show} results:")
    for rank, hit in enumerate(hits[:args.show], start=1):
        mark = "  <-- correct" if hit["source"] in question["expected"] else ""
        print(f"  [{rank}] {hit['score']:.3f}  {hit['source']}, page {hit['page']}{mark}")
        print(f"       {hit['text'][:160]}...")

    print(f"\nBest chunk of each correct paper (searching the top {DEPTH}):")
    for name in question["expected"]:
        rank, hit = next(((r, h) for r, h in enumerate(hits, 1) if h["source"] == name), (None, None))
        if hit is None:
            print(f"  {name}: not in the top {DEPTH}")
        else:
            print(f"  {name}: rank {rank}, score {hit['score']:.3f}, page {hit['page']}")
            print(f"       {hit['text'][:300]}...")


if __name__ == "__main__":
    main()
