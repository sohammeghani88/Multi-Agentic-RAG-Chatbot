import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
import time

# from src.ingestion.pipeline import ingest_folder
from src.graph.router_graph import build_rag_graph
from src.llm_model.groq_llm import llm
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()
st.set_page_config(page_title="Agentic RAG", layout="wide")
st.title("🤖 Agentic RAG Application")


if "graph" not in st.session_state:
    st.session_state.graph = build_rag_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingested" not in st.session_state:
    st.session_state.ingested = False


# ---------------------------
# Sidebar – Ingestion
# ---------------------------
# with st.sidebar:
#     st.header("📂 Document Ingestion")

#     folder_path = st.text_input(
#         "Folder path",
#         value=r"C:\Users\megha\OneDrive\Desktop\MultiAgent_Project_Files"
#     )

#     if st.button("Ingest Documents"):
#         path = Path(folder_path)
#         if path.exists() and path.is_dir():
#             ingest_folder(path)
#             st.session_state.ingested = True
#             st.success("✅ Documents ingested")
#         else:
#             st.error("❌ Invalid folder path")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask your question...")

if not question:
    st.stop()

st.session_state.messages.append({"role": "user", "content": question})
with st.chat_message("user"):
    st.markdown(question)

trimmed_history = st.session_state.messages[-5:]

with st.chat_message("assistant"):
    status_box = st.empty()
    answer_box = st.empty()

    final_state = None


    for event in st.session_state.graph.stream({
        "question": question,
        "chat_history": trimmed_history
    }):
        node, state = next(iter(event.items()))
        final_state = state
        status_box.markdown(f"🔄 Running **{node}** agent")

    if final_state.get("rewrite_required"):
        reason = final_state.get("reason", "Please rephrase your question.")
        answer_box.markdown(f"⚠️ {reason}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": reason
        })
        st.stop()


    prompt_inputs = final_state.get("final_prompt_inputs")
    if not prompt_inputs:
        answer_box.markdown("No context available to answer.")
        st.session_state.messages.append({
            "role": "assistant",
            "content": "No context available to answer."
        })
        st.stop()

    prompt = ChatPromptTemplate.from_template(
    """
    You are a document-grounded assistant.

    Your responsibilities:
    - Use Chat History ONLY to understand the user's intent.
    - Use Context as the ONLY source of factual information.
    - Give answers in detail if there is sufficient information in the Context.

    Strict rules:
    - Do NOT use chat history as factual knowledge.
    - Do NOT use external or prior knowledge.
    - Answer ONLY the parts of the question that are explicitly supported by the Context.
    - If a part of the question is NOT answered by the Context:
        - Do NOT guess or fabricate.
        - Explicitly state that this part is not covered.

    Response format rules:
    - If ALL parts of the question are missing from the Context, respond EXACTLY with:
      "The provided document has no context regarding this question."
    - If SOME parts are answerable and some are missing:
        - Answer the supported parts first.
        - End your response with this exact sentence:
          "Some aspects of the question are not covered in the provided document."

    Chat History (intent understanding only):
    {chat_history}

    Context (sole source of truth):
    {context}

    Question:
    {question}
    """
)



    prompt_value = prompt.invoke(prompt_inputs)

    final_answer = ""
    for chunk in llm.stream(prompt_value):
        if chunk.content:
            final_answer += chunk.content
            answer_box.markdown(final_answer)
            time.sleep(0.03)

st.session_state.messages.append({
    "role": "assistant",
    "content": final_answer
})

with st.expander("Final Agent State"):
    st.json(final_state)
