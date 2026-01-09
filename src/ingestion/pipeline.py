from src.ingestion.folder_loader import is_supported_file
from src.ingestion.text_extractor import extract_text
from src.processing.cleaner import clean_text
from src.processing.chunker import split_text
from src.processing.embeddings import get_embedding_model
from src.vectorstore.qdrant_store import store_embeddings
from src.llm_model.groq_llm import llm


def ingest_file(file_path: str):
    if not is_supported_file(file_path):
        return False
    
    all_chunks = []
    
    docs = extract_text(file_path, llm)
    for doc in docs:
        clean = clean_text(doc.page_content)
        chunks = split_text(clean, doc.metadata)
        all_chunks.extend(chunks)

    embedding_model = get_embedding_model()
    # reset_collection(embedding_model)  
    store_embeddings(all_chunks, embedding_model)

    return True