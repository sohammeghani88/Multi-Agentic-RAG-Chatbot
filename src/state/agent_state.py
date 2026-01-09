from typing import TypedDict, Optional, List, Any

class AgentState(TypedDict, total=False):
    # user input
    user_query: str
    rewritten_query: Optional[str]

    # control flags
    need_classification: Optional[bool]
    rewrite_required: Optional[bool]

    # analyzer outputs
    domain: Optional[str]
    needs_multiple_docs: Optional[bool]
    confidence: Optional[float]
    reason: Optional[str]

    # retrieval
    documents: Optional[List[Any]]

    # final output
    answer: Optional[str]
