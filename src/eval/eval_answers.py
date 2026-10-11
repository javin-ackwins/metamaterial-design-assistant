"""
Step 6.4: Evaluate the answers (LLM-as-a-judge)
-----------------------------------------------
For every question in data/eval/eval_set.csv:
  1. the RAG system answers it (src/rag/qa.py)
  2. a second LLM call (the "judge") grades the answer for
       correctness  - does it match your reference answer?
       faithfulness - is every claim supported by the excerpts it was given?
  3. refusals and citations are checked with simple rules (no LLM needed)

Run from the project root:
    python -m src.eval.eval_answers --label answers_max2
    python -m src.eval.eval_answers --label answers_max1 --max-per-paper 1
    python -m src.eval.eval_answers --label quick_test --limit 3

If the daily API quota runs out, the script stops cleanly. Run the SAME
command again later (e.g. tomorrow): finished questions are skipped and it
continues where it stopped. Use --restart to start a label from scratch.

Outputs:
    data/eval/answers/<label>.jsonl     every answer and its grades, for reading
    data/eval/answer_experiments.csv    one summary row per run
"""

import argparse
import csv
import json
import re
import time
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI

from src.eval.eval_retrieval import load_eval_set
from src.rag.config import EMBEDDING_MODEL, LLM_MODEL, MAX_PER_PAPER, PROJECT_ROOT, TOP_K
from src.rag.qa import answer

# The judge can use a different model than the one answering. This spreads the
# work over two daily quotas, and avoids a model grading its own answers.
# Set JUDGE_MODEL in config.py; if it is missing, the answering model is used.
try:
    from src.rag.config import JUDGE_MODEL
except ImportError:
    JUDGE_MODEL = LLM_MODEL

EVAL_DIR = PROJECT_ROOT / "data" / "eval"
LOG_PATH = EVAL_DIR / "answer_experiments.csv"
DELAY_SECONDS = 8   # pause between questions to stay inside free-tier rate limits

JUDGE_PROMPT = """You are grading an answer produced by a research assistant.

Question:
{question}

Reference answer (written by an expert):
{reference}

Excerpts the assistant was given:
{context}

Assistant's answer:
{answer}

Grade two things:
1. correctness: compare the answer with the reference answer.
   2 = contains the key facts of the reference answer
   1 = partially correct or missing important facts
   0 = wrong, or does not answer the question
2. faithfulness: check every claim in the answer against the excerpts.
   2 = every claim is supported by the excerpts
   1 = mostly supported, with minor unsupported details
   0 = contains important claims not supported by the excerpts

Reply with JSON only, no other text:
{{"correctness": 0, "faithfulness": 0, "reason": "one short sentence"}}"""


class DailyQuotaExceeded(Exception):
    """The free-tier requests-per-day limit is used up; waiting minutes won't help."""


def with_retry(call, retries=4):
    """Run an LLM call, retrying on short-term limits; stop at once on daily limits."""
    for attempt in range(1, retries + 1):
        try:
            return call()
        except Exception as e:
            message = str(e)
            if "PerDay" in message:
                raise DailyQuotaExceeded(message) from e
            rate_limited = "429" in message or "RESOURCE_EXHAUSTED" in message
            busy = "503" in message or "UNAVAILABLE" in message
            if (rate_limited or busy) and attempt < retries:
                wait = 30 * attempt if rate_limited else 5 * attempt
                print(f"    (LLM {'rate limit' if rate_limited else 'busy'}, waiting {wait} s...)")
                time.sleep(wait)
            else:
                raise


def invoke_with_retry(llm, prompt):
    return with_retry(lambda: llm.invoke(prompt).text)


def judge(llm, question, reference, context, answer_text):
    prompt = JUDGE_PROMPT.format(question=question, reference=reference,
                                 context=context, answer=answer_text)
    raw = invoke_with_retry(llm, prompt)
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    try:
        grades = json.loads(cleaned)
        return int(grades["correctness"]), int(grades["faithfulness"]), grades.get("reason", "")
    except (ValueError, KeyError, TypeError):
        print(f"    (could not read the judge's reply: {raw[:80]!r})")
        return None, None, "judge reply could not be parsed"


def answer_with_retry(question, max_per_paper):
    return with_retry(lambda: answer(question, max_per_paper=max_per_paper))


def load_done(out_path):
    """Rows already finished in an earlier (interrupted) run of this label."""
    if not out_path.exists():
        return []
    with open(out_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(questions, max_per_paper, out_path, done_rows):
    judge_llm = ChatGoogleGenerativeAI(model=JUDGE_MODEL)
    rows = list(done_rows)
    done_ids = {r["id"] for r in done_rows}
    todo = [q for q in questions if q["id"] not in done_ids]
    if done_ids:
        print(f"Continuing: {len(done_ids)} questions already done, {len(todo)} to go.\n")

    with open(out_path, "a", encoding="utf-8") as out:   # append: keeps earlier progress
        for i, q in enumerate(todo, start=1):
            answerable = bool(q["expected"])
            result = answer_with_retry(q["question"], max_per_paper)
            cited = sum(s["cited"] for s in result["sources"])

            row = {
                "id": q["id"], "type": q["type"], "question": q["question"],
                "answerable": answerable, "answer": result["answer"],
                "refused": result["refused"], "citations": cited,
                "sources": [f"[{s['n']}] {s['source']} p{s['page']}" for s in result["sources"]],
                "correctness": None, "faithfulness": None, "reason": "",
            }

            # Only grade real answers; a refusal of an answerable question is simply wrong
            if answerable and not result["refused"]:
                context = "\n\n".join(f"[{s['n']}] {s['text']}" for s in result["sources"])
                c, f, reason = judge(judge_llm, q["question"], q["reference_answer"],
                                     context, result["answer"])
                row.update(correctness=c, faithfulness=f, reason=reason)

            if answerable:
                status = ("REFUSED (wrong)" if result["refused"]
                          else f"correct {row['correctness']}/2, faithful {row['faithfulness']}/2, {cited} cited")
            else:
                status = "refused (right)" if result["refused"] else "ANSWERED (should refuse)"
            print(f"  [{q['id']:>3}] {status:<40} {q['question'][:55]}")

            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()   # save each finished question immediately
            rows.append(row)
            if i < len(todo):
                time.sleep(DELAY_SECONDS)
    return rows


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    graded = [r for r in answerable if r["correctness"] is not None]

    def share(items, condition):
        return sum(condition(r) for r in items) / len(items) if items else float("nan")

    return {
        "correctness": share(graded, lambda r: r["correctness"] / 2),
        "fully_correct": share(graded, lambda r: r["correctness"] == 2),
        "faithfulness": share(graded, lambda r: r["faithfulness"] / 2),
        "fully_faithful": share(graded, lambda r: r["faithfulness"] == 2),
        "cites_sources": share([r for r in answerable if not r["refused"]], lambda r: r["citations"] > 0),
        "false_refusals": share(answerable, lambda r: r["refused"]),
        "correct_refusals": share(unanswerable, lambda r: r["refused"]),
        "overall_correct": share(answerable, lambda r: (r["correctness"] or 0) / 2),
    }


def log_experiment(label, max_per_paper, n, metrics):
    header = ["date", "label", "llm", "judge", "embedding_model", "k", "max_per_paper", "questions"] + list(metrics)
    new_file = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), label, LLM_MODEL, JUDGE_MODEL,
                         EMBEDDING_MODEL, TOP_K, max_per_paper or "none", n]
                        + [f"{v:.3f}" for v in metrics.values()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="short name for this run, e.g. answers_max2")
    parser.add_argument("--max-per-paper", type=int, default=MAX_PER_PAPER,
                        help="max chunks per paper (0 = no limit; default from config.py)")
    parser.add_argument("--limit", type=int, help="only use the first N questions (for a quick test)")
    parser.add_argument("--restart", action="store_true", help="ignore earlier progress for this label")
    args = parser.parse_args()

    questions = load_eval_set()
    if args.limit:
        questions = questions[:args.limit]
    print(f"Answering with {LLM_MODEL}, judging with {JUDGE_MODEL}, "
          f"max per paper: {args.max_per_paper or 'no limit'}.\n")

    out_path = EVAL_DIR / "answers" / f"{args.label}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and out_path.exists():
        out_path.unlink()
    question_ids = {q["id"] for q in questions}
    done = [r for r in load_done(out_path) if r["id"] in question_ids]

    try:
        rows = evaluate(questions, args.max_per_paper, out_path, done)
    except DailyQuotaExceeded:
        finished = len(load_done(out_path))
        print(f"\nDaily API quota used up. Progress is saved ({finished} of {len(questions)} done).")
        print("Run the same command again after the quota resets to continue.")
        return

    metrics = summarize(rows)

    print(f"\nResults for '{args.label}':")
    for name, value in metrics.items():
        shown = "n/a" if value != value else f"{value:.1%}"   # value != value means NaN
        print(f"  {name:<17} {shown}")
    print(f"\nEvery answer and its grade: {out_path.relative_to(PROJECT_ROOT)}")
    if not args.limit:
        log_experiment(args.label, args.max_per_paper, len(rows), metrics)
        print(f"Summary logged to {LOG_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
