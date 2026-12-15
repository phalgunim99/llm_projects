"""Find the documents that match an alert or question."""
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from .chunking import readable_name
from .embedding_generator import embed_texts
from .vector_db import load_index

# Cosine similarity of the best chunk. Chosen on the development half of the alerts (see README).
NO_MATCH = 0.35    # below this, nothing in the documents is about the question
WEAK_MATCH = 0.60  # below this, show the result but say that it may not fit


# Filler words. Without this list, "pod keeps restarting all the time" matches on "all the time".
STOPWORDS = set(
    "a about after again all also am an and any anymore are as at be been before but by can cannot could did do does "
    "doesn don down during each for from get gets had has have he her how i if in into is isn it its just keeps like ll "
    "me more most my no nor not of off on one only or other our out over own re same she should so some such t than that "
    "the their them then there these they this those time times to too under until up very was we were what when where "
    "which while who why will with won you your s".split()
)


def tokenize(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", readable_name(text).lower()) if w not in STOPWORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class Retriever:
    def __init__(self, store: Path | None = None):
        self.index, self.chunks = load_index(store)
        self.bm25 = BM25Okapi([tokenize(c["search"]) for c in self.chunks])
        self.by_source = defaultdict(list)
        for i, chunk in enumerate(self.chunks):
            self.by_source[chunk["source"]].append(i)
        self.by_title = {Path(src).stem.lower(): src for src in self.by_source}
        self.by_title |= {c["title"].lower(): c["source"] for c in self.chunks}

    def _rank(self, scores) -> list[str]:
        """Rank documents by their best chunk."""
        best = {src: max(scores[i] for i in ids) for src, ids in self.by_source.items()}
        return sorted(best, key=lambda s: (-best[s], s))

    def search(self, query: str, top_k: int = 3) -> dict:
        """Returns {"match": "exact" | "good" | "weak" | "none", "documents": [...]}."""
        similarity = [0.0] * len(self.chunks)
        scores, ids = self.index.search(embed_texts([query]), len(self.chunks))
        for score, i in zip(scores[0], ids[0]):
            similarity[i] = float(score)

        # Reciprocal rank fusion: merge the meaning-based and the word-based ranking.
        points = defaultdict(float)
        for ranking in (self._rank(similarity), self._rank(self.bm25.get_scores(tokenize(query)))):
            for pos, src in enumerate(ranking):
                points[src] += 1 / (60 + pos)
        ranked = sorted(points, key=lambda s: (-points[s], s))

        # If the query contains a document's exact name, such as an alert name, that document wins.
        named = [self.by_title[w] for w in re.findall(r"\w+", query.lower()) if w in self.by_title]
        best = max(similarity)
        match = "exact" if named else "good" if best >= WEAK_MATCH else "weak" if best >= NO_MATCH else "none"
        if match == "none":
            return {"match": match, "documents": []}
        documents = []
        for src in list(dict.fromkeys(named + ranked))[:top_k]:
            ids = self.by_source[src]
            documents.append({
                "source": src, "title": self.chunks[ids[0]]["title"],
                "similarity": round(max(similarity[i] for i in ids), 3),
                "chunks": [self.chunks[i] for i in ids],
                "best_chunk": max(ids, key=lambda i: similarity[i]) - ids[0],
            })
        return {"match": match, "documents": documents}


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
