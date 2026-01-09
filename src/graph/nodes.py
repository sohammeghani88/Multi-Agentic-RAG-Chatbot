from src.graph.state import AgentState

def rewrite_request_node(state: AgentState) -> AgentState:
    state["rewrite_message"] = (
        "❗ Your question is unclear or incomplete.\n\n"
        "Please rephrase your question with more details."
    )
    return state