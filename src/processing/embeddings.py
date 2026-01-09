from langchain_community.embeddings import OllamaEmbeddings

def get_embedding_model():
    return OllamaEmbeddings(model="mxbai-embed-large",base_url="https://413bd764d7d0.ngrok-free.app/")


# from langchain_huggingface import HuggingFaceEmbeddings

# def get_embedding_model():
#     return HuggingFaceEmbeddings(
#         model_name="intfloat/e5-large-v2",
#         encode_kwargs={"normalize_embeddings": True}
#     )