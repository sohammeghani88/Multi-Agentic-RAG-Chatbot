from groq import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from src.graph.state import AgentState
from src.llm_model.groq_llm import llm 
import logging
from src.vectorstore.qdrant_store import COLLECTION_NAME
from langchain_core.output_parsers import PydanticOutputParser
from src.vectorstore.domain_registry import get_domain_descriptions_qdrant  


class ClassificationSchema(BaseModel):
    domains: list[str]

parser = PydanticOutputParser(pydantic_object=ClassificationSchema)
format_instructions = parser.get_format_instructions()

CLASSIFY_PROMPT = """
You are an expert domain classification agent.

Your task is to determine which domain(s) best match the user's intent.

Conversation context:
{chat_history}

Available domains (with meaning):
{domains}

User question:
{question}

Instructions:
- Carefully understand the user's intent and goal.
- Compare the intent against the MEANING of each domain, not just keywords.
- Use conversation context to resolve follow-up or incomplete questions.
- Select ALL relevant domains if the question spans multiple areas.
- Do consider multiple queries in one prompt that may relate to different domains. 
- If no domain clearly matches, return ["general"].
- Do NOT invent new domains.

Output Rules:
- Respond ONLY in valid JSON.
- Use the exact domain names from the available list.
- Do not include explanations or extra text.

Expected JSON format:
{format_instructions}
"""




prompt = ChatPromptTemplate.from_template(CLASSIFY_PROMPT)


def classification_node(state: AgentState) -> AgentState:
    chat_history = state.get("chat_history", [])

    try:
        domain_map = get_domain_descriptions_qdrant(COLLECTION_NAME)

    except Exception as e:
        logging.error(f"Error fetching domain descriptions: {e}")
        domain_map = {}

    if not domain_map:
        domain_map = {"general": "general questions"}
    
    formatted_domains = "\n".join(
        f"{domain}: {desc}" for domain, desc in domain_map.items()
    )
    print(f"Available domains:\n{formatted_domains}")

    response = llm.invoke(
        prompt.format_messages(
            question=state["question"],
            domains=formatted_domains,
            chat_history=chat_history,
            format_instructions=format_instructions
        )
    )

    try:
        parsed = parser.parse(response.content)

        predicted = [
            d.lower().strip()
            for d in parsed.domains
            if d.lower().strip() in domain_map
        ]

        if not predicted:
            predicted = ["general"]
        print(f"Predicted domains: {predicted}")
        logging.info(f"Predicted domains: {predicted}")

    except Exception:
        logging.warning(f"Invalid JSON from classifier: {response.content}")
        predicted = ["general"]

    return {
        **state,
        "domains": predicted,
        "chat_history": chat_history,
    }