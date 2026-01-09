from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_text(text: str, metadata: dict, chunk_size=500, overlap=50) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )

    chunks = splitter.split_text(text)

    return [
        Document(page_content=chunk, metadata=metadata)
        for chunk in chunks
    ]
