from langgraph.graph import StateGraph, END
from src.agents.decision_agent import decision_node
from src.agents.classification_agent import classification_node
from src.graph.nodes import rewrite_request_node
from src.agents.retrieval_agent import retrieval_node
from src.graph.state import AgentState

def build_rag_graph():
    graph = StateGraph(AgentState)

    graph.add_node("decision", decision_node)
    graph.add_node("rewrite_request", rewrite_request_node)
    graph.add_node("classification", classification_node)
    graph.add_node("retrieval", retrieval_node)

    graph.set_entry_point("decision")

    graph.add_conditional_edges(
        "decision",
        lambda state:
            "rewrite_request"
            if state["rewrite_required"]
            else (
                "classification"
                if state["need_classification"]
                else "retrieval"
            ),
        {
            "rewrite_request": "rewrite_request",
            "classification": "classification",
            "retrieval": "retrieval",
        }
    )

    graph.add_edge("classification", "retrieval")
    graph.add_edge("rewrite_request", END)
    graph.add_edge("retrieval", END)

    return graph.compile()
