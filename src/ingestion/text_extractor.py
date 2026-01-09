import os
import logging
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, CSVLoader
from src.processing.domain_discovery import discover_domain, normalize_domain

def extract_text_from_file(file_path: str) -> list[Document]:
    ext = file_path.split(".")[-1].lower()

    if ext == "txt":
        return read_txt(file_path)

    elif ext in ["docx", "doc"]:
        return read_docx(file_path)

    elif ext == "pdf":
        return read_pdf(file_path)
    
    elif ext == "csv":
        return read_csv(file_path)
    
    return []

def read_pdf(file_path: str) -> list[Document]:
    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        return docs
    except Exception as e:
        logging.exception(f"Failed to extract PDF: {file_path} | {e}")
        return []


def read_txt(file_path: str) -> list[Document]:
    try:
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        return docs
    except Exception as e:
        logging.exception(f"Failed to extract TXT: {file_path} | {e}")
        return []


def read_docx(file_path: str) -> list[Document]:
    try:
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
        return docs
    except Exception as e:
        logging.exception(f"Failed to extract DOCX: {file_path} | {e}")
        return []


def read_csv(file_path: str) -> list[Document]:
    try:
        loader = CSVLoader(
            file_path=file_path,
            csv_args={
                "delimiter": ",",
                "quotechar": '"'
            }
        )
        docs = loader.load()
        return docs
    except Exception as e:
        logging.exception(f"Failed to extract CSV: {file_path} | {e}")
        return []


def extract_text(file_path: str, llm) -> list[Document]:
    filename = os.path.basename(file_path)
    logging.info(f"Loading file: {filename}")

    pages = extract_text_from_file(file_path)
    if not pages:
        return []

    combined_text = "\n".join(p.page_content for p in pages[:5])

    discovery = discover_domain(llm, combined_text)

    domain = normalize_domain(discovery["domain"])
    confidence = discovery["confidence"]
    description = discovery.get("domain_description", "")

    logging.info(
        f"Domain detected: {domain} | confidence={confidence}"
    )

    base_metadata = {
        "source": filename,
        "full_path": file_path,
        "domain": domain,
        "domain_description": description,
        "domain_confidence": confidence,
    }

    enriched_docs = []

    for i, page in enumerate(pages):
        page.metadata.update(base_metadata)
        page.metadata["page"] = i + 1
        enriched_docs.append(page)

    return enriched_docs
