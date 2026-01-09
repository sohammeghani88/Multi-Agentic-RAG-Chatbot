from src.graph.state import AgentState
from src.processing.embeddings import get_embedding_model
from src.vectorstore.qdrant_store import get_vectorstore
from qdrant_client.models import Filter, FieldCondition, MatchAny


# def get_retriever(domains: list[str]):
#     vectorstore = get_vectorstore(get_embedding_model())

#     domain_filter = Filter(
#         must=[
#             FieldCondition(
#                 key="metadata.domain",
#                 match=MatchAny(any=domains)
#             )
#         ]
#     )

#     return vectorstore.as_retriever(
#         search_kwargs={"k": 12, "filter": domain_filter}
#     )


def retrieval_node(state: AgentState) -> AgentState:
    domains = state.get("domains", [])
    chat_history = state.get("chat_history", [])

    vectorstore = get_vectorstore(get_embedding_model())

    if not domains or "general" in domains:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(state["question"])
    else:
        
        all_docs = []
        for domain in domains:
            retriever = vectorstore.as_retriever(
                search_kwargs={
                    "k": 8,  
                    "filter": Filter(
                        must=[
                            FieldCondition(
                                key="metadata.domain",
                                match=MatchAny(any=[domain])
                            )
                        ]
                    )
                }
            )
            all_docs.extend(retriever.invoke(state["question"]))

        docs = list({doc.page_content: doc for doc in all_docs}.values())

    context = "\n\n".join(
        f"[{doc.metadata.get('domain', 'general')}]\n{doc.page_content}"
        for doc in docs
    )

    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in chat_history
    )

    return {
        **state,
        "final_prompt_inputs": {
            "chat_history": history_text,
            "context": context,
            "question": state["question"]
        }
    }
