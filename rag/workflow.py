"""LangGraph: score every panel in parallel, then order the queue by severity."""
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from rag.panels import PANELS, assess_panel


class State(TypedDict):
    data: dict
    symptoms: list
    results: Annotated[list, operator.add]
    queue: list


def fan_out(state):
    return [Send("assess", {"panel": p, "data": state["data"], "symptoms": state["symptoms"]})
            for p in PANELS]


def assess(task):
    return {"results": [assess_panel(task["panel"], task["data"], task["symptoms"])]}


def combine(state):
    return {"queue": sorted(state["results"], key=lambda r: -r["severity"])}


g = StateGraph(State)
g.add_node("assess", assess)
g.add_node("combine", combine)
g.add_conditional_edges(START, fan_out, ["assess"])
g.add_edge("assess", "combine")
g.add_edge("combine", END)
graph = g.compile()


def triage(data: dict, symptoms: list) -> list:
    return graph.invoke({"data": data, "symptoms": symptoms, "results": []})["queue"]
