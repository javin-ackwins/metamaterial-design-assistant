"""
Step 10.1: Chat interface (Streamlit)
-------------------------------------
A web chat for the agent. The UI never imports the agent or the tools: it only
talks to the FastAPI service over HTTP, so the two run as separate programs
(or separate containers):

        browser  ->  Streamlit UI  ->  FastAPI  ->  agent  ->  tools / RAG

Dispersion plots: when the agent ran compute_band_structure, the UI asks
/band-structure/plot for the same lattice and shows the image.

Run (with the API already running on port 8000), from the project root:
    streamlit run src/ui/app.py
"""

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TIMEOUT = 180          # design and comparison tools can take a while

EXAMPLES = [
    "Why are low-frequency band gaps hard to achieve with Bragg scattering?",
    "What is the band gap of a diatomic chain with m1 = 2 kg, m2 = 1 kg and k = 1000 N/m?",
    "Design an inertial amplification lattice that blocks 2.5 to 3.5 Hz.",
    "Is local resonance or inertial amplification lighter for blocking 2.5 to 3.5 Hz, and why?",
]

st.set_page_config(page_title="Metamaterial Design Assistant", page_icon="〰️", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []        # {"role", "content", "tool_calls", "plots"}
if "session_id" not in st.session_state:
    st.session_state.session_id = None    # the API keeps the conversation memory


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Metamaterial Design Assistant")
    st.caption("A tool-calling agent over 37 research papers (RAG), a Bloch-wave "
               "band-structure solver and NSGA-II inverse design.")

    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.success(f"API online · {health['llm']}")
    except requests.RequestException:
        st.error(f"API not reachable at {API_URL}. Start it first, e.g. "
                 "`uvicorn src.api.main:app` or `docker compose up`.")

    if st.button("New conversation", use_container_width=True):
        if st.session_state.session_id:
            try:
                requests.delete(f"{API_URL}/agent/{st.session_state.session_id}", timeout=5)
            except requests.RequestException:
                pass
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()

    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.example = example

    st.caption("Calculations use 1D lumped-parameter models; inertial amplification "
               "designs assume ideal lever joints unless a joint stiffness is given.")


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def render(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for png in message.get("plots", []):
            st.image(png, caption="Dispersion diagram (band gaps shaded)", width=480)
        calls = message.get("tool_calls", [])
        if calls:
            with st.expander(f"Tools used ({len(calls)})"):
                for call in calls:
                    st.markdown(f"**{call['tool']}**")
                    st.json(call["args"], expanded=False)


def fetch_plots(tool_calls):
    """Get a dispersion plot for every successful band-structure calculation."""
    plots = []
    for call in tool_calls:
        if call["tool"] != "compute_band_structure":
            continue
        try:
            r = requests.post(f"{API_URL}/band-structure/plot", json=call["args"], timeout=30)
            if r.status_code == 200:
                plots.append(r.content)
        except requests.RequestException:
            pass
    return plots


def ask_agent(question):
    """Send a question to the API; returns (answer, tool_calls)."""
    payload = {"question": question, "session_id": st.session_state.session_id}
    try:
        r = requests.post(f"{API_URL}/agent", json=payload, timeout=TIMEOUT)
    except requests.RequestException as e:
        return f"Could not reach the API: {e}", []
    if r.status_code == 404:                      # API restarted: conversation is gone
        st.session_state.session_id = None
        return "The conversation expired (the API was restarted). Please ask again.", []
    if r.status_code != 200:
        return f"API error {r.status_code}: {r.json().get('detail', r.text)}", []
    data = r.json()
    st.session_state.session_id = data["session_id"]
    return data["answer"], data["tool_calls"]


st.title("Ask, compute or design")
for message in st.session_state.messages:
    render(message)

prompt = st.chat_input("Ask about the literature, compute a band gap, or design a lattice...")
prompt = prompt or st.session_state.pop("example", None)

if prompt:
    user_message = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    render(user_message)

    with st.spinner("Thinking... (design and comparison tools can take 10-20 seconds)"):
        answer, tool_calls = ask_agent(prompt)
        plots = fetch_plots(tool_calls)

    reply = {"role": "assistant", "content": answer, "tool_calls": tool_calls, "plots": plots}
    st.session_state.messages.append(reply)
    render(reply)
