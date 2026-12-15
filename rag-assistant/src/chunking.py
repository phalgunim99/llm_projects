"""Split long sections into overlapping pieces that fit the embedding model."""
import re


def chunk_text(text: str, size: int = 160, overlap: int = 30) -> list[str]:
    """Pieces of at most `size` words. Breaks at line ends where possible, so that lists and
    commands stay in one piece."""
    chunks, current = [], []  # current holds (line, word count)
    for line in text.splitlines():
        words = line.split()
        while len(words) > size:  # a single very long line
            if current:
                chunks.append("\n".join(l for l, _ in current))
                current = []
            chunks.append(" ".join(words[:size]))
            words = words[size - overlap:]
            line = " ".join(words)
        if sum(n for _, n in current) + len(words) > size:
            chunks.append("\n".join(l for l, _ in current))
            kept, total = [], 0
            for item in reversed(current):
                if total + item[1] > overlap:
                    break
                kept.insert(0, item)
                total += item[1]
            current = kept
        current.append((line, len(words)))
    if any(n for _, n in current):
        chunks.append("\n".join(l for l, _ in current))
    return [c.strip() for c in chunks if c.strip()]


def readable_name(name: str) -> str:
    """KubePodCrashLooping -> Kube Pod Crash Looping"""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name).replace("_", " ")


def make_chunks(sections: list[dict]) -> list[dict]:
    """Every chunk also gets a 'search' text that names the document and section it came from.
    "Check the logs" means nothing unless you know which alert it belongs to."""
    chunks = []
    for s in sections:
        for piece in chunk_text(s["text"]):
            label = " - ".join(x for x in (readable_name(s["title"]), s["heading"]) if x)
            chunks.append({**s, "text": piece, "search": f"{label}\n{piece}"})
    return chunks
