from typing import List
import re

def chunk_text(text: str, chunk_size_words: int = 500) -> List[str]:
    words = re.findall(r"\S+", text)
    chunks = []
    for i in range(0, len(words), chunk_size_words):
        chunks.append(' '.join(words[i:i+chunk_size_words]))
    return chunks
