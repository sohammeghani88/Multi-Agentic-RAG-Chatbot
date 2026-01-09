from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance,Filter
import os, time
from langchain_core.documents import Document

from src.processing.embeddings import get_embedding_model

COLLECTION_NAME = "multi_agentic_rag_docs"

def get_client():
    # print(os.getenv("QDRANT_URL"), os.getenv("QDRANT_API_KEY"))
    return QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=300
    )

def store_embeddings(documents: list[Document], embedding_model):
    client = get_client()

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )
    
    BATCH_SIZE = 8 
    print(f"Storing {len(documents)} documents in batches of {BATCH_SIZE}...")
    
    for i in range(0, len(documents), BATCH_SIZE):
        batch = documents[i:i+BATCH_SIZE]
        vectorstore.add_documents(batch)
        print(f"batch {i//BATCH_SIZE + 1} added with {len(batch)} documents.")
        time.sleep(0.1)
        # vectorstore.add_documents(documents)  
    return vectorstore

def reset_collection(embedding_model):
    client = get_client()

    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=get_vector_size(embedding_model),
            distance=Distance.COSINE
        )
    )

def get_vectorstore(embedding_model):
    client = get_client()

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model,
    )


def get_vector_size(embedding_model) -> int:
    if not hasattr(embedding_model, "_cached_dim"):
        embedding_model._cached_dim = len(  
            embedding_model.embed_query("dimension check")
        )
    return embedding_model._cached_dim