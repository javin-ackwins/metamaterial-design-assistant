"""
Step 8.2: Evaluate the agent
----------------------------
Runs every prompt in data/eval/agent_eval.json through a fresh agent and checks:

  tool_choice      the agent called all expected tools and nothing unexpected
                   (tools listed under "optional_tools" are allowed either way)
  arguments        the arguments of the expected tool calls are correct
                   (numbers within 1%, text exactly)
  number_fidelity  every number in the answer can be traced to a tool result or
                   to the user's prompt (catches invented numbers)
  clarification    for prompts with missing information, the agent asks for it

Run from the project root:
    python -m src.eval.eval_agent --label agent_v1
    python -m src.eval.eval_agent --label quick --only C1 L1

Outputs:
    data/eval/agent_runs/<label>.jsonl    every answer, tool call and check
    data/eval/agent_experiments.csv       one summary row per run
"""

import argparse
import csv
import json
import re
import time
from datetime import datetime

from src.agent.agent import Agent
from src.rag.config import LLM_MODEL, PROJECT_ROOT

EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "agent_eval.json"
RUNS_DIR = PROJECT_ROOT / "data" / "eval" / "agent_runs"
LOG_PATH = PROJECT_ROOT / "data" / "eval" / "agent_experiments.csv"
DELAY_SECONDS = 8      # pause between prompts (free-tier rate limits)

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_in(text):
    return [float(n) for n in NUMBER.findall(text)]


def is_supported(text_value, supported, rel_tol=0.01):
    """A reported number is supported if it matches a known number, allowing for
    rounding to the decimals shown (0.02064 -> 0.021) and for fractions shown as
    percentages (0.343 -> 34.3%)."""
    value = float(text_value)
    if value.is_integer() and 0 <= value <= 9:
        return True                    # small integers (counts, '1D', list numbers)
    decimals = len(text_value.split(".")[1]) if "." in text_value else 0
    half_step = 0.5 * 10 ** -decimals + 1e-12
    for s in supported:
        if abs(value - s) <= max(rel_tol * abs(s), half_step):
            return True
        if abs(value / 100 - s) <= half_step / 100:      # shown as a percentage
            return True
    return False


def check_arguments(expected, actual):
    """Compare expected arguments with the ones the agent used."""
    wrong = {}
    for name, want in expected.items():
        got = actual.get(name)
        if isinstance(want, (int, float)):
            ok = isinstance(got, (int, float)) and abs(got - want) <= 0.01 * abs(want)
        else:
            ok = got == want
        if not ok:
            wrong[name] = {"expected": want, "got": got}
    return wrong


def evaluate_case(case):
    agent = Agent()
    start = time.time()
    result = agent.ask(case["prompt"])
    seconds = time.time() - start

    called = [c["tool"] for c in result["tool_calls"]]
    expected = set(case["expected_tools"])
    allowed = expected | set(case.get("optional_tools", []))
    tool_choice_ok = expected <= set(called) and set(called) <= allowed

    # Arguments: check the first call of each tool that has expected arguments
    arg_errors = {}
    for tool_name, want in case.get("expected_args", {}).items():
        call = next((c for c in result["tool_calls"] if c["tool"] == tool_name), None)
        arg_errors[tool_name] = (check_arguments(want, call["args"]) if call
                                 else {"_": "tool not called"})
    args_ok = all(not errors for errors in arg_errors.values()) if arg_errors else None

    # Number fidelity: numbers in the answer vs numbers in tool results and the prompt
    supported = numbers_in(case["prompt"])
    for call in result["tool_calls"]:
        supported += numbers_in(json.dumps(call["result"]) if not isinstance(call["result"], str)
                                else call["result"])
    answer_numbers = NUMBER.findall(result["answer"])   # keep as text to see the rounding
    unsupported = [n for n in answer_numbers if not is_supported(n, supported)]
           # Keep only citations from literature searches (the excerpt text is copyrighted)
    for call in result["tool_calls"]:
        if call["tool"] == "search_papers" and isinstance(call["result"], str):
            call["result"] = {"citations": [line.rstrip(":") for line in call["result"].splitlines()
                                            if line.startswith("Excerpt from (")]}
    asked = None
    if case["category"] == "clarify":
        asked = "?" in result["answer"]

    return {
        "id": case["id"], "category": case["category"], "prompt": case["prompt"],
        "answer": result["answer"], "tools_called": called,
        "tool_calls": result["tool_calls"], "tool_choice_ok": tool_choice_ok,
        "args_ok": args_ok, "arg_errors": arg_errors,
        "numbers_in_answer": len(answer_numbers), "unsupported_numbers": unsupported,
        "asked_for_info": asked, "seconds": round(seconds, 1),
    }


def summarize(rows):
    def share(items):
        items = [x for x in items if x is not None]
        return sum(items) / len(items) if items else float("nan")
    total_numbers = sum(r["numbers_in_answer"] for r in rows)
    unsupported = sum(len(r["unsupported_numbers"]) for r in rows)
    return {
        "tool_choice": share([r["tool_choice_ok"] for r in rows]),
        "arguments": share([r["args_ok"] for r in rows]),
        "number_fidelity": 1 - unsupported / total_numbers if total_numbers else float("nan"),
        "clarification": share([r["asked_for_info"] for r in rows]),
        "avg_tool_calls": sum(len(r["tools_called"]) for r in rows) / len(rows),
        "avg_seconds": sum(r["seconds"] for r in rows) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--only", nargs="*", help="run only these case ids, e.g. C1 L1")
    args = parser.parse_args()

    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    print(f"Running {len(cases)} agent cases with {LLM_MODEL}.\n")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / f"{args.label}.jsonl"
    rows = []
    with open(out_path, "w", encoding="utf-8") as out:
        for i, case in enumerate(cases, start=1):
            row = evaluate_case(case)
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            out.flush()
            flags = []
            if not row["tool_choice_ok"]:
                flags.append(f"TOOLS {row['tools_called']}")
            if row["args_ok"] is False:
                flags.append("ARGS")
            if row["unsupported_numbers"]:
                flags.append(f"NUMBERS {row['unsupported_numbers'][:3]}")
            if row["asked_for_info"] is False:
                flags.append("DID NOT ASK")
            status = "ok" if not flags else "; ".join(flags)
            print(f"  [{row['id']}] {status:<45} {row['prompt'][:50]}")
            if i < len(cases):
                time.sleep(DELAY_SECONDS)

    metrics = summarize(rows)
    print(f"\nResults for '{args.label}':")
    for name, value in metrics.items():
        shown = "n/a" if value != value else (f"{value:.1f}" if name.startswith("avg") else f"{value:.1%}")
        print(f"  {name:<16} {shown}")
    print(f"\nDetails: {out_path.relative_to(PROJECT_ROOT)}")

    if not args.only:
        new_file = not LOG_PATH.exists()
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["date", "label", "llm", "cases"] + list(metrics))
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), args.label, LLM_MODEL,
                             len(rows)] + [f"{v:.3f}" for v in metrics.values()])
        print(f"Summary logged to {LOG_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
