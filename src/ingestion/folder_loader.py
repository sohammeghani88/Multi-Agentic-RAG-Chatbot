from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv"}

def is_supported_file(file_path: str) -> bool:
    path = Path(file_path)
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
