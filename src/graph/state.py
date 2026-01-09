from typing import Dict, TypedDict, List, Optional

class AgentState(TypedDict):
    question: str
    rewritten_question: Optional[str]       
    need_classification: Optional[bool]     
    rewrite_required: Optional[bool]       
    reason: Optional[str]                   
    domains: Optional[List[str]]            
    retrieved_answer: Optional[str]   
    rewrite_message: Optional[str]
    chat_history: List[Dict[str, str]]
    context: str
    final_prompt_inputs: dict | None
   
