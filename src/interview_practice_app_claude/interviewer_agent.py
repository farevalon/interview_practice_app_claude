"""AI interviewer agent (tab 2), built with LangGraph.

Every turn (start of the interview, or a new answer from the candidate) runs the graph once:

    START -+- no plan yet ---> plan -------------------------------------+
           |                                                              v
           +- answer given --> assess -+- follow_up / next_competency -> interviewer <-> tools
                                       |                                  |
                                       +- finish --> finish --> END      +--> END (question asked)

- plan:        extracts the job's key competencies (strict JSON) = the interview plan.
- assess:      scores the last answer for the current competency and decides what comes next (strict JSON,
               schemas.InterviewTurn): a follow-up question, the competency to probe next, or the end.
               Limits (questions, follow-ups per competency) are enforced in code, not left to the LLM.
- interviewer: LLM with two search tools bound. It looks up the job description and the candidate's documents,
               then asks one question. At most MAX_TOOL_ROUNDS look-ups per question.
- tools:       LangGraph ToolNode; the tools are a free keyword search over the documents (no extra API calls).
- finish:      closing statement.

All LLM calls go through llm_api (defensive rules, data tags, cost guard, usage recording). The state is plain data
kept in st.session_state between turns, so no LangGraph checkpointer is needed; the tool-loop messages start empty
in every turn.
"""
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

import llm_api
import schemas
from cost_tokens import AppError

MAX_QUESTIONS = 8       # questions per interview, follow-ups included
MAX_FOLLOW_UPS = 2      # follow-up questions per competency
MAX_TOOL_ROUNDS = 2     # look-ups before the interviewer has to ask
HISTORY_TURNS = 6       # transcript entries the LLM sees


class InterviewState(TypedDict, total=False):
    docs: dict                  # jd, cv, motivation, gaps, context (all documents, already in data tags)
    competencies: list[dict]    # name, description, status (open / active / done), score, follow_ups
    current: int                # index of the competency being probed
    transcript: list[dict]      # role (interviewer / candidate), content, plus kind, competency, reason, lookups,
                                # score, feedback, missing
    answer: str                 # the new candidate answer ("" on the first turn)
    plan: dict                  # kind (question / follow_up / finish), focus, reason of the next step
    questions: int
    finished: bool
    messages: Annotated[list, add_messages]   # tool loop of the current turn


# ---------------------------------------------------------------- tools: keyword search over the documents
def _chunks(text: str, size: int = 400) -> list[str]:
    """Group lines into passages of up to ~size characters (CVs are line-based, so sentences don't work well)."""
    chunks, cur = [], ""
    for line in filter(None, map(str.strip, (text or "").splitlines())):
        if cur and len(cur) + len(line) > size:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{line}".strip()
    return chunks + [cur] if cur else chunks


def _search(sources: dict[str, str], query: str, k: int = 3) -> str:
    words = set(re.findall(r"[a-z0-9+#]{3,}", query.lower()))
    scored = [(sum(w in chunk.lower() for w in words), name, chunk)
              for name, text in sources.items() for chunk in _chunks(text)]
    hits = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]
    if not hits:
        return "No matching passage found."
    return "\n\n".join(llm_api.wrap("document", chunk, name=name) for _, name, chunk in hits)


def make_tools(docs: dict) -> list:
    @tool
    def search_job_description(query: str) -> str:
        """Search the job description for requirements, responsibilities or technologies related to the query."""
        return _search({"Job Description": docs.get("jd", "")}, query)

    @tool
    def search_candidate_documents(query: str) -> str:
        """Search the candidate's CV, motivation letter and gap notes for experience, projects or skills related to
        the query."""
        return _search({"CV": docs.get("cv", ""), "Motivation Letter": docs.get("motivation", ""),
                        "Topics Not an Exact Match": docs.get("gaps", "")}, query)

    return [search_job_description, search_candidate_documents]


# ---------------------------------------------------------------- helpers
def _history(transcript: list[dict]) -> str:
    lines = [llm_api.wrap("interview_question" if e["role"] == "interviewer" else "candidate_answer", e["content"])
             for e in transcript[-HISTORY_TURNS:] if e.get("kind") != "refusal"]
    return "\n".join(lines) or "(no questions asked yet)"


def _plan_table(competencies: list[dict]) -> str:
    return "\n".join(f"{i}. {c['name']} - {c['description']} [status: {c['status']}, evidence score: "
                     f"{'not asked yet' if c['score'] is None else c['score']}, follow-ups: {c['follow_ups']}]"
                     for i, c in enumerate(competencies, 1))


def _last_question(transcript: list[dict]) -> str:
    return next((e["content"] for e in reversed(transcript) if e["role"] == "interviewer"
                 and e.get("kind") in ("question", "follow_up")), "")


# ---------------------------------------------------------------- nodes
def plan_node(state: InterviewState) -> dict:
    comps = llm_api.extract_competencies(state["docs"]["jd"])
    competencies = [{"name": c["name"], "description": c["description"], "status": "open", "score": None,
                     "follow_ups": 0} for c in comps]
    competencies[0]["status"] = "active"
    return {"competencies": competencies, "current": 0,
            "plan": {"kind": "question", "focus": f"Open the interview with a question about: "
                                                   f"{competencies[0]['name']} - {competencies[0]['description']}",
                     "reason": "The interview starts with the first key competency of the job."}}


def assess_node(state: InterviewState) -> dict:
    comps = [dict(c) for c in state["competencies"]]
    cur, transcript = state["current"], [dict(e) for e in state["transcript"]]
    current = comps[cur]
    task = (f"{state['docs']['context']}\n\n### Interview plan (competencies of this job)\n{_plan_table(comps)}\n\n"
            f"### Interview so far\n{_history(transcript[:-1])}\n\n"
            f"### Current competency\n{cur + 1}. {current['name']} - {current['description']}\n\n"
            f"{llm_api.wrap('interview_question', _last_question(transcript))}\n\n"
            f"{llm_api.wrap('candidate_answer', state['answer'])}{llm_api.ANSWER_REMINDER}\n\n"
            "Task: You are the interviewer. Assess the last answer for the current competency and decide the next "
            f"step. Questions asked so far: {state['questions']} of at most {MAX_QUESTIONS}. Follow-ups on this "
            f"competency: {current['follow_ups']} of at most {MAX_FOLLOW_UPS}. Ask a follow-up when the answer is "
            "vague, lacks concrete evidence or opens an interesting point; otherwise move on to the competency that "
            "is most important for this job and not yet covered."
            + llm_api.practice_rules("difficulty", "persona", "detail"))
    turn = llm_api.ask_json(task, schemas.InterviewTurn, 1200)

    current["score"] = turn.score
    transcript[-1].update(score=turn.score, feedback=turn.feedback, missing=turn.missing)
    action, reason = turn.next_action, turn.reason
    open_ = [i for i, c in enumerate(comps) if c["status"] == "open"]
    # The LLM decides, the code keeps the interview within its limits.
    if state["questions"] >= MAX_QUESTIONS:
        action, reason = "finish", f"The interview has reached its maximum of {MAX_QUESTIONS} questions."
    elif action == "follow_up" and current["follow_ups"] >= MAX_FOLLOW_UPS:
        action = "next_competency"
    elif action == "finish" and open_:
        action = "next_competency"  # finish only when every competency has been asked about
    if action == "next_competency" and not open_:
        action = "finish"

    if action == "follow_up":
        current["follow_ups"] += 1
        plan = {"kind": "follow_up", "focus": turn.focus, "reason": reason}
    else:
        current["status"] = "done"
        if action == "finish":
            plan = {"kind": "finish", "focus": "", "reason": reason}
        else:
            nxt = turn.next_competency - 1
            if nxt not in open_:
                nxt, reason = open_[0], f"Next open competency in the interview plan. {reason}"
            cur = nxt
            comps[cur]["status"] = "active"
            focus = turn.focus if turn.next_competency - 1 == nxt else f"{comps[cur]['name']} - {comps[cur]['description']}"
            plan = {"kind": "question", "focus": focus, "reason": reason}
    return {"competencies": comps, "current": cur, "transcript": transcript, "plan": plan}


def make_interviewer_node(tools: list):
    def interviewer_node(state: InterviewState) -> dict:
        new = []
        if not state.get("messages"):
            current, plan = state["competencies"][state["current"]], state["plan"]
            system = (st_system_prompt() + llm_api.INTERVIEWER_RULES
                      + llm_api.practice_rules("difficulty", "persona") + llm_api.GUARDRAILS + llm_api.language_rule())
            task = (f"### Interview so far\n{_history(state['transcript'])}\n\n"
                    f"### Next step\nCompetency: {current['name']} - {current['description']}\n"
                    f"Ask a {'follow-up question on the last answer' if plan['kind'] == 'follow_up' else 'new question'}"
                    f" that probes: {plan['focus']}\nLook up the relevant passages first, then ask.")
            new = [SystemMessage(system), HumanMessage(task)]
        messages = list(state.get("messages", [])) + new
        rounds = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        reply = llm_api.llm_with_tools(messages, tools if rounds < MAX_TOOL_ROUNDS else [], max_tokens=600)
        if reply.tool_calls:
            return {"messages": new + [reply]}
        lookups = [f"{call['name']}: {call['args'].get('query', '')}"
                   for m in messages if isinstance(m, AIMessage) for call in m.tool_calls]
        entry = {"role": "interviewer", "content": reply.text.strip(), "kind": state["plan"]["kind"],
                 "competency": state["competencies"][state["current"]]["name"],
                 "reason": state["plan"]["reason"], "lookups": lookups}
        return {"messages": new + [reply], "transcript": state["transcript"] + [entry],
                "questions": state["questions"] + 1}
    return interviewer_node


def finish_node(state: InterviewState) -> dict:
    scores = "\n".join(f"- {c['name']}: {'not asked' if c['score'] is None else c['score']}/100"
                       for c in state["competencies"])
    closing = llm_api.ask(
        f"{state['docs']['context']}\n\n### Evidence scores per competency in this interview\n{scores}\n\n"
        "Task: You were the interviewer. Write a short closing statement for the candidate (3-5 sentences): thank "
        "them, name the strongest and the weakest competency of this interview, and one concrete thing to prepare "
        "before the real interview." + llm_api.practice_rules("persona", "detail"), 600)
    entry = {"role": "interviewer", "content": closing, "kind": "closing", "reason": state["plan"]["reason"]}
    return {"transcript": state["transcript"] + [entry], "finished": True}


def st_system_prompt() -> str:
    """Selected system prompt file + job position focus (same as for every other LLM call)."""
    import streamlit as st
    return st.session_state.system_prompt_text + llm_api.role_rule()


# ---------------------------------------------------------------- graph
def build_graph(docs: dict):
    tools = make_tools(docs)
    g = StateGraph(InterviewState)
    g.add_node("plan", plan_node)
    g.add_node("assess", assess_node)
    g.add_node("interviewer", make_interviewer_node(tools))
    g.add_node("tools", ToolNode(tools))
    g.add_node("finish", finish_node)
    g.add_conditional_edges(START, lambda s: "assess" if s.get("competencies") else "plan", ["plan", "assess"])
    g.add_edge("plan", "interviewer")
    g.add_conditional_edges("assess", lambda s: "finish" if s["plan"]["kind"] == "finish" else "interviewer",
                            ["interviewer", "finish"])
    g.add_conditional_edges("interviewer", lambda s: "tools" if s["messages"][-1].tool_calls else END,
                            ["tools", END])
    g.add_edge("tools", "interviewer")
    g.add_edge("finish", END)
    return g.compile()


def _run(state: dict) -> dict:
    try:
        out = build_graph(state["docs"]).invoke({**state, "messages": []}, {"recursion_limit": 20})
    except GraphRecursionError as e:
        raise AppError(f"The interviewer agent did not finish its turn: {e}")
    out.pop("messages", None)  # the tool loop is only needed within one turn
    return out


def start(docs: dict) -> dict:
    """Plan the interview and ask the first question."""
    return _run({"docs": docs, "transcript": [], "questions": 0, "finished": False, "answer": ""})


def answer(state: dict, text: str) -> dict:
    """Add the candidate's answer, assess it and ask the next question (or finish). The given state is not changed,
    so the previous state is kept if this turn fails."""
    transcript = state["transcript"] + [{"role": "candidate", "content": text}]
    return _run({**state, "transcript": transcript, "answer": text})


# Mermaid source of the graph above, with the decisions as edge labels (shown in the app with st.mermaid_chart).
# LangGraph's own draw_mermaid() puts HTML into the labels and leaves conditional edges unlabeled, so the diagram is
# written by hand - keep it in sync with build_graph().
DIAGRAM = """
flowchart TD
    start([New turn]) -->|no plan yet| plan[plan: key competencies of the job]
    start -->|answer given| assess[assess: score the answer, decide the next step]
    plan --> interviewer[interviewer: LLM with search tools]
    assess -->|follow_up| interviewer
    assess -->|next_competency| interviewer
    assess -->|finish| finish[finish: closing statement]
    interviewer -->|tool call| tools[tools: search job description / candidate documents]
    tools -->|search results| interviewer
    interviewer -->|question asked| done([Wait for the next answer])
    finish --> ended([Interview finished])
"""


def graph_diagram() -> str:
    return DIAGRAM
