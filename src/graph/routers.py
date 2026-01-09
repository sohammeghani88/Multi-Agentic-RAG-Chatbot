from src.graph.state import AgentState

def route_after_decision(state: AgentState) -> str:
    if state["need_classification"]:
        return "classification"
    return "end"    