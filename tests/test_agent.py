"""
Step 8.1: Tests for the agent loop.
A scripted fake LLM replaces Gemini, so the tests are fast, free and repeatable:
it returns pre-written replies (tool calls or answers) in order.

Run from the project root:
    python -m pytest tests -v
"""

from langchain_core.messages import AIMessage, ToolMessage

from src.agent.agent import Agent


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.replies.pop(0)


def tool_call(name, args, call_id="1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id,
                                              "type": "tool_call"}])


DIATOMIC = {"lattice": "diatomic", "m1": 2.0, "m2": 1.0, "k": 1000.0}


def test_agent_runs_the_tool_and_returns_the_answer():
    llm = ScriptedLLM([tool_call("compute_band_structure", DIATOMIC),
                       AIMessage("The band gap is 5.033-7.118 Hz.")])
    result = Agent(llm=llm).ask("What is the band gap of this diatomic chain?")
    assert result["answer"] == "The band gap is 5.033-7.118 Hz."
    assert [c["tool"] for c in result["tool_calls"]] == ["compute_band_structure"]
    assert result["tool_calls"][0]["result"]["band_gaps"][0]["lower_hz"] == 5.033


def test_tool_result_is_sent_back_to_the_llm():
    llm = ScriptedLLM([tool_call("compute_band_structure", DIATOMIC), AIMessage("done")])
    agent = Agent(llm=llm)
    agent.ask("gap?")
    tool_messages = [m for m in agent.history if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1 and "5.033" in tool_messages[0].content


def test_unknown_tool_returns_an_error_instead_of_crashing():
    llm = ScriptedLLM([tool_call("make_coffee", {}), AIMessage("Sorry, I can't do that.")])
    result = Agent(llm=llm).ask("coffee?")
    assert "Unknown tool" in result["tool_calls"][0]["result"]["error"]
    assert result["answer"] == "Sorry, I can't do that."


def test_bad_arguments_return_an_error_instead_of_crashing():
    llm = ScriptedLLM([tool_call("compute_band_structure", {"lattice": "pentagon"}),
                       AIMessage("That lattice type is not supported.")])
    result = Agent(llm=llm).ask("pentagon lattice?")
    assert "error" in result["tool_calls"][0]["result"]


def test_agent_stops_after_max_steps():
    llm = ScriptedLLM([tool_call("compute_band_structure", DIATOMIC, str(i)) for i in range(10)])
    result = Agent(llm=llm, max_steps=3).ask("loop forever")
    assert llm.calls == 3
    assert "stopped after 3 steps" in result["answer"]


def test_conversation_memory_and_reset():
    llm = ScriptedLLM([AIMessage("first"), AIMessage("second")])
    agent = Agent(llm=llm)
    agent.ask("question one")
    agent.ask("question two")
    assert len(agent.history) == 5        # system + 2 questions + 2 answers
    agent.reset()
    assert len(agent.history) == 1
