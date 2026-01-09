from fastapi import FastAPI, UploadFile, File
from pathlib import Path
from src.ingestion.pipeline import ingest_file
import shutil

main = FastAPI()

UPLOAD_DIR = Path("uploaded_docs")
UPLOAD_DIR.mkdir(exist_ok=True)


@main.post("/upload/")
async def upload_files(files: list[UploadFile] = File(...)):
    from src.processing.embeddings import get_embedding_model
    from src.vectorstore.qdrant_store import reset_collection
    
    reset_collection(get_embedding_model())

    ingested_files = []
    skipped_files = []

    for file in files:
        file_location = UPLOAD_DIR / file.filename

        with open(file_location, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        success = ingest_file(str(file_location))

        if success:
            ingested_files.append(file.filename)
        else:
            skipped_files.append(file.filename)

    return {
        "status": "completed",
        "ingested_files": ingested_files,
        "skipped_files": skipped_files
    }
