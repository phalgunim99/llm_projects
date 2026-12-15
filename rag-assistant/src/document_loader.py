import os
from typing import List
from pathlib import Path

def load_text_from_file(path: str) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == '.pdf':
        try:
            import fitz
            doc = fitz.open(str(path))
            txt = []
            for p in doc:
                txt.append(p.get_text())
            return '\n'.join(txt)
        except Exception:
            return path.read_text(errors='ignore')
    else:
        return path.read_text(errors='ignore')

def load_documents(folder: str) -> List[dict]:
    docs = []
    for p in Path(folder).glob('**/*'):
        if p.is_file() and p.suffix.lower() in {'.txt', '.md', '.pdf', '.html'}:
            docs.append({'path': str(p), 'text': load_text_from_file(str(p))})
    return docs
