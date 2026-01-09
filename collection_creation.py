from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

# Collection name
collection_name = "multi_agentic_rag_docs"

# Embedding dimension — must match your embedding model
embedding_dim = 768

# Create collection
try:
    client.recreate_collection(
        collection_name=collection_name,  
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE)
    )
    print(f"Collection '{collection_name}' created successfully!")
except Exception as e:
    print("Error creating collection:", e)
