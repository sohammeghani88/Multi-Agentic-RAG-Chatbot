from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from src.graph.state import AgentState
from src.llm_model.groq_llm import llm

class DecisionSchema(BaseModel):
    need_classification: bool
    rewrite_required: bool
    reason: str

parser = PydanticOutputParser(pydantic_object=DecisionSchema)
format_instructions = parser.get_format_instructions()

DECISION_PROMPT = """
You are a decision-making agent in a multi-agent RAG system.

Your job is to decide routing based on the current question
AND the previous conversation.

Conversation so far:
{chat_history}

Current question:
{question}

Decisions to make:
1. need_classification → true if the question (considering chat history)
   is a domain-specific information request.
2. rewrite_required → true ONLY if the question is unclear or incomplete
   AND cannot be resolved using chat history.

Rules:
- Greetings or small talk (e.g., "hi", "hello", "how are you"):
  → need_classification = false
  → rewrite_required = true

- Follow-up questions that clearly refer to previous context
  (e.g., "explain more", "what about eligibility", "same policy"):
  → need_classification = true
  → rewrite_required = false

- Vague or incomplete questions that CANNOT be resolved
  even after using chat history:
  → rewrite_required = true

- Clear domain-specific questions:
  → need_classification = true
  → rewrite_required = false

Respond ONLY in valid JSON matching the following keys:
{format_instructions}
"""

prompt = ChatPromptTemplate.from_template(DECISION_PROMPT)

def decision_node(state: AgentState) -> AgentState:
    question = state["question"]
    chat_history = state.get("chat_history", [])

    response = llm.invoke(
        prompt.format_messages(question=question, chat_history=chat_history, format_instructions=format_instructions)
    )

    try:
        decision = parser.parse(response.content)
    except Exception as e:
        decision = DecisionSchema(
            need_classification=True,
            rewrite_required=True,
            reason=f"LLM output invalid: {str(e)}"
        )
    return {
        **state,
        "chat_history": chat_history,
        "need_classification": decision.need_classification,
        "rewrite_required": decision.rewrite_required,
        "reason": decision.reason
    }
