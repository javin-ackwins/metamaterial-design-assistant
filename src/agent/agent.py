"""
Step 8.1: The agent
-------------------
A tool-calling agent, written as a plain loop so every step is visible:

    1. Send the conversation + the tool descriptions to the LLM.
    2. If the LLM replies with tool calls, run each tool and add its result
       to the conversation as a ToolMessage, then go back to 1.
    3. If the LLM replies with plain text, that is the final answer.

Frameworks such as LangGraph wrap exactly this loop. The conversation history
is kept between questions, so follow-up questions work.

Chat with it, from the project root:
    python -m src.agent.agent
"""

import json
import time

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.rag.config import LLM_MODEL, PROJECT_ROOT
from src.tools.agent_tools import ALL_TOOLS

load_dotenv(PROJECT_ROOT / ".env")

MAX_STEPS = 6   # max LLM rounds per question, so a confused agent cannot loop forever

SYSTEM_PROMPT = """You are a research and design assistant for vibration metamaterials, \
phononic crystals and inertial amplification. You have four tools:
- search_papers: the literature (37 research papers). Use for theory, mechanisms,
  published results and methods.
- compute_band_structure: band gaps of a 1D lattice with given masses and stiffnesses.
- design_lattice: find parameters that block a target frequency range.
- compare_mechanisms: compare local resonance and inertial amplification for a target range.

Rules:
1. Statements about the literature must come from search_papers results. Cite them
   exactly as each excerpt is labelled, e.g. (Banerjee et al., 2021, p. 1). Never use
   numbered citations like [1], and never cite from memory.
2. Every number you report (frequencies, masses, gap widths) must come from a tool result.
   Never calculate band gaps yourself.
3. If a calculation needs values the user did not give, either ask for them or say clearly
   which default values you used (the design tools default to m = 1 kg, k = 1000 N/m).
4. When presenting designs or comparisons, mention the model assumptions the tool returns.
5. If a tool returns an error, fix the arguments and try again, or explain the problem.
6. If the papers do not cover a question, say so instead of guessing.
7. Be concise. Always give units (Hz, kg, N/m).
8. Write units and symbols as plain text (for example: m_r = 0.5 kg, 3.1 Hz). Do not use LaTeX.
9. Explanations of why something happens must come from search_papers results. If you add
   your own interpretation, label it clearly as an interpretation."""


def call_with_retry(call, retries=3):
    """Retry briefly when the API is busy; stop at once if the daily quota is used up."""
    for attempt in range(1, retries + 1):
        try:
            return call()
        except Exception as e:
            message = str(e)
            if "PerDay" in message:
                raise RuntimeError("Daily API quota used up. Try again after it resets.") from e
            if any(code in message for code in ("429", "503", "UNAVAILABLE")) and attempt < retries:
                time.sleep(10 * attempt)
            else:
                raise


class Agent:
    def __init__(self, llm=None, tools=ALL_TOOLS, max_steps=MAX_STEPS, verbose=False):
        if llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(model=LLM_MODEL)
        self.llm = llm.bind_tools(tools)          # the LLM now sees the tool schemas
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.verbose = verbose
        self.reset()

    def reset(self):
        """Forget the conversation."""
        self.history = [SystemMessage(SYSTEM_PROMPT)]

    def _run_tool(self, call):
        tool = self.tools.get(call["name"])
        if tool is None:
            return {"error": f"Unknown tool '{call['name']}'. Available: {', '.join(self.tools)}."}
        try:
            return tool.invoke(call["args"])
        except Exception as e:           # bad arguments etc.: tell the LLM, don't crash
            return {"error": f"{type(e).__name__}: {e}"}

    def ask(self, question):
        """Answer one question. Returns the answer and a trace of every tool call."""
        self.history.append(HumanMessage(question))
        trace = []
        for _ in range(self.max_steps):
            response = call_with_retry(lambda: self.llm.invoke(self.history))
            self.history.append(response)

            if not response.tool_calls:                      # plain text = final answer
                return {"answer": response.text, "tool_calls": trace}

            for call in response.tool_calls:                 # run every requested tool
                if self.verbose:
                    args = json.dumps(call["args"])
                    print(f"  -> {call['name']}({args[:120]}{'...' if len(args) > 120 else ''})")
                result = self._run_tool(call)
                trace.append({"tool": call["name"], "args": call["args"], "result": result})
                content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                self.history.append(ToolMessage(content=content, tool_call_id=call["id"],
                                                name=call["name"]))

        answer = (f"I stopped after {self.max_steps} steps without reaching an answer. "
                  "Please try rephrasing the question.")
        self.history.append(AIMessage(answer))
        return {"answer": answer, "tool_calls": trace}


if __name__ == "__main__":
    agent = Agent(verbose=True)
    print("Metamaterial design assistant. Type a question, 'reset' to start over, 'q' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        if question.lower() == "reset":
            agent.reset()
            print("(conversation cleared)")
            continue
        if not question:
            continue
        result = agent.ask(question)
        print(f"\nAssistant: {result['answer']}")
        plots = [c["result"].get("plot_path") for c in result["tool_calls"]
                 if isinstance(c["result"], dict) and c["result"].get("plot_path")]
        for path in plots:
            print(f"(plot saved: {path})")
