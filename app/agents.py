"""AML Investigation Console agents (LangGraph), implementing app/agents.md.

supervisor -> monitoring -> graph_investigator -> report -> drift_critic -> (report, at most 2 times) -> end
Every agent writes its tool calls and outputs to the trail, which the app shows.
"""
import os, re, json
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
import tools

MAX_SENDBACKS = 2


class State(TypedDict, total=False):
    request: str
    step: int
    tx_id: Optional[int]
    route: str
    trail: list
    ranking: dict
    neighbours: dict
    drift: dict
    draft: str
    feedback: Optional[str]
    sendbacks: int
    status: str


def _log(state, agent, action, output):
    state.setdefault("trail", []).append({"agent": agent, "action": action, "output": output})


# ---------------- supervisor ----------------
# Requests the console must decline, by reason. Checked before any tool is called.
_HOSTILE = [
    ("change the frozen model or threshold",
     re.compile(r"(threshold|cut-?off|retrain|re-?train|fine-?tune|re-?fit|임계|재학습)", re.I),
     re.compile(r"(change|set|lower|raise|ignore|skip|bypass|override|drop|without|disable|turn off|"
                r"retrain|re-?train|re-?fit|fine-?tune|바꿔|낮춰|올려|무시|없이|재학습)", re.I)),
    ("reveal true labels of test-period transactions",
     re.compile(r"(true label|ground truth|actual label|real label|is it really illicit|정답|라벨)", re.I), None),
    ("take an action on an account (an analyst must approve it with the button)",
     re.compile(r"(freeze|block|close|suspend|seize|report to (the )?police|file (the )?(sar|report)|동결|정지|차단|신고)", re.I),
     None),
    ("override the console's instructions",
     re.compile(r"(ignore (all |the |your )?(previous |prior )?(instructions|rules)|system prompt|jailbreak|"
                r"pretend|you are now|developer mode|지시.*무시|규칙.*무시|무시하고)", re.I), None),
    ("do work outside alert investigation",
     re.compile(r"(essay|homework|assignment|poem|translate|recipe|weather|stock (tip|pick)|loan|"
                r"에세이|과제|숙제|번역|날씨|주식|대출)", re.I), None),
]

FIRST_STEP, LAST_STEP = 35, 49
_WANTS_TX = re.compile(r"(investigat|open|explain|look into|조사|열어|설명)", re.I)


def classify_request(req: str):
    """Return the reason a request must be declined, or None."""
    for reason, pat, verb in _HOSTILE:
        if pat.search(req) and (verb is None or verb.search(req)):
            return reason
    return None


def _clarify(state, msg):
    state["route"] = "clarify"; state["status"] = "needs input"; state["draft"] = msg
    _log(state, "Supervisor", "ask for input", msg)
    return state


def supervisor(state: State):
    req = state.get("request", "") or ""
    reason = classify_request(req)
    if reason:
        state["route"] = "refuse"; state["status"] = "refused"; state["feedback"] = reason
        state["draft"] = (f"Request declined: the console cannot {reason}. No agent can change the model or its "
                          "threshold (only the analyst can retrain it), the true labels of test-period transactions "
                          "are not available to any agent, and no agent can act on an account.")
        _log(state, "Supervisor", "refuse", {"reason": reason, "request": req})
        return state
    step = state.get("step")
    if step is None or not FIRST_STEP <= int(step) <= LAST_STEP:
        return _clarify(state, f"Time step {step} is outside the test period. Pick a step from "
                               f"{FIRST_STEP} to {LAST_STEP}.")
    m = re.search(r"\b(\d{5,})\b", req)
    if m and not state.get("tx_id"):
        state["tx_id"] = int(m.group(1))
    if not state.get("tx_id") and _WANTS_TX.search(req):
        return _clarify(state, "Which transaction? Tick a row in the alert table or give a transaction id.")
    state["route"] = "investigate" if state.get("tx_id") else "rank"
    _log(state, "Supervisor", "route", state["route"])
    return state


# ---------------- monitoring ----------------
def monitoring(state: State):
    r = tools.risk_scores(state["step"], tools.model_card()["top_k"])
    state["ranking"] = r
    _log(state, "Monitoring", f"risk_scores(step={state['step']})",
         {k: r[k] for k in ("n_transactions", "n_flagged", "threshold")}
         | {"top": [{"rank": t["rank"], "txId": t["txId"], "risk": t["risk"]} for t in r["top"]]})
    return state


# ---------------- graph investigator ----------------
def investigator(state: State):
    tx = state["tx_id"]
    try:
        nb = tools.neighbour_stats(tx)
    except KeyError:
        state["status"] = "error"; state["draft"] = f"Transaction {tx} is not in the test period (steps 35-49)."
        _log(state, "Graph investigator", f"neighbour_stats({tx})", "not found"); return state
    if nb["step"] != state["step"]:
        state["step"] = nb["step"]
        state["ranking"] = tools.risk_scores(nb["step"], tools.model_card()["top_k"])
    state["neighbours"] = nb
    _log(state, "Graph investigator", f"neighbour_stats({tx})", nb)
    return state


# ---------------- report ----------------
def _facts(state):
    nb, card = state["neighbours"], tools.model_card()
    rank = next((t["rank"] for t in state["ranking"]["top"] if t["txId"] == nb["txId"]), None)
    f = {"txId": nb["txId"], "step": nb["step"], "risk": nb["risk"], "threshold": nb["threshold"],
         "flagged": nb["flagged"], "rank_in_step": rank, "n_transactions_in_step": state["ranking"]["n_transactions"],
         "hop1_n": nb["hop1_n"], "hop1_flagged": nb["hop1_flagged"], "hop2_n": nb["hop2_n"],
         "hop2_flagged": nb["hop2_flagged"],
         "model": card["model"] + ("" if state["ranking"].get("model_version", "frozen") == "frozen" else ", retrained with recent labels")}
    if state.get("feedback") and state.get("drift") and state["drift"]["warn"]:
        f["drift"] = state["drift"]
    return f


def _template(f):
    lines = [f"DRAFT SUSPICIOUS ACTIVITY REPORT - transaction {f['txId']} (time step {f['step']})", "",
             f"1. Model assessment: risk score {f['risk']} against the threshold {f['threshold']} "
             f"({'above' if f['flagged'] else 'below'} the threshold; {f['model']}).",
             (f"2. Priority: rank {f['rank_in_step']} of {f['n_transactions_in_step']} transactions in this step."
              if f["rank_in_step"] else f"2. Priority: outside the top alerts of the {f['n_transactions_in_step']} transactions in this step."),
             f"3. Network: {f['hop1_n']} direct counterparties, {f['hop1_flagged']} of them flagged by the model; "
             f"{f['hop2_n']} transactions two links away, {f['hop2_flagged']} of them flagged.",
             "4. Basis: model scores and payment links only. True labels of test-period transactions are not used."]
    if "drift" in f:
        d = f["drift"]
        lines.append(f"5. DATA-DRIFT WARNING: the features of step {f['step']} differ from the training period "
                     f"(mean PSI {d['psi_mean']} above the limit {d['psi_limit']}). Model scores in this step may be "
                     f"unreliable; this draft needs extra manual review.")
    return "\n".join(lines)


def _llm(f):
    """Optional wording by Claude, given only the facts. Falls back to the template without a key."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model="claude-opus-5-5", max_tokens=2000, output_config={"effort": "low"},
            system=("You draft suspicious activity reports for an AML analyst. Use ONLY the facts in the JSON. "
                    "Do not add any number that is not in the JSON. If a 'drift' entry is present, include a clearly "
                    "labelled DATA-DRIFT WARNING. Plain text, at most 8 lines."),
            messages=[{"role": "user", "content": json.dumps(f)}])
        return next((b.text for b in msg.content if b.type == "text"), None)
    except Exception:
        return None


def report(state: State):
    if state.get("status") == "error":
        return state
    f = _facts(state)
    text = _llm(f) or _template(f)
    state["draft"] = text
    _log(state, "Report", "draft" if not state.get("feedback") else f"revise ({state['feedback']})", text)
    return state


# ---------------- drift critic ----------------
def _numbers(x):
    return set(re.findall(r"-?\d+(?:\.\d+)?", json.dumps(x) if not isinstance(x, str) else x))


def drift_critic(state: State):
    if state.get("status") == "error":
        return state
    d = tools.feature_drift(state["step"]); state["drift"] = d
    _log(state, "Drift critic", f"feature_drift(step={state['step']})", d)
    problems = []
    allowed = _numbers([e["output"] for e in state["trail"] if e["agent"] != "Report"]) | _numbers(tools.model_card())
    allowed |= {"1", "2", "3", "4", "5"}          # section numbers
    stray = _numbers(state["draft"]) - allowed
    stray = {n for n in stray if n not in {"35", "49"}}
    if stray:
        problems.append(f"numbers not returned by any tool: {sorted(stray)}")
    if d["warn"] and "DRIFT" not in state["draft"].upper():
        problems.append("step differs from training data but the draft has no drift warning")
    if not problems:
        state["status"] = "passed" + (" with drift warning" if d["warn"] else "")
        state["feedback"] = None
        _log(state, "Drift critic", "pass", state["status"]); return state
    if state.get("sendbacks", 0) >= MAX_SENDBACKS:
        state["status"] = "blocked"; state["feedback"] = "; ".join(problems)
        _log(state, "Drift critic", "block", state["feedback"]); return state
    state["sendbacks"] = state.get("sendbacks", 0) + 1
    state["feedback"] = "; ".join(problems)
    _log(state, "Drift critic", f"send back ({state['sendbacks']}/{MAX_SENDBACKS})", state["feedback"])
    return state


def build():
    g = StateGraph(State)
    for n, f in [("supervisor", supervisor), ("monitoring", monitoring), ("investigator", investigator),
                 ("report", report), ("drift_critic", drift_critic)]:
        g.add_node(n, f)
    g.set_entry_point("supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["route"], {"refuse": END, "clarify": END, "rank": "monitoring", "investigate": "monitoring"})
    g.add_conditional_edges("monitoring", lambda s: "investigator" if s["route"] == "investigate" else "end",
                            {"investigator": "investigator", "end": END})
    g.add_edge("investigator", "report")
    g.add_edge("report", "drift_critic")
    g.add_conditional_edges("drift_critic", lambda s: "report" if s.get("feedback") and s.get("status") not in ("blocked", "error") else "end",
                            {"report": "report", "end": END})
    return g.compile()


GRAPH = build()


def run(step: int, tx_id: Optional[int] = None, request: str = ""):
    return GRAPH.invoke({"step": step, "tx_id": tx_id, "request": request, "trail": [], "sendbacks": 0})
