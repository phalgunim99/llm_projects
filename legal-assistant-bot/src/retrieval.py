"""Search over the English explanations and the German law with one multilingual model."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config

BATCH = 16
MAX_TOKENS = 512


class Embedder:
    """multilingual-e5-small, run with ONNX. It expects "query: " and "passage: " in front of texts."""

    def __init__(self):
        import onnxruntime
        from tokenizers import Tokenizer

        if config.EMBED_MODEL_PATH:
            model, tokenizer = (str(Path(config.EMBED_MODEL_PATH) / f) for f in ("model_quantized.onnx", "tokenizer.json"))
        else:
            from huggingface_hub import hf_hub_download

            model = hf_hub_download(config.EMBED_REPO, "onnx/model_quantized.onnx")
            tokenizer = hf_hub_download(config.EMBED_REPO, "tokenizer.json")
        self.session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def __call__(self, texts: list[str], kind: str) -> np.ndarray:
        # Similar lengths together, so that short texts are not padded to the longest one.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            encoded = self.tokenizer.encode_batch([f"{kind}: {texts[i]}" for i in ids])
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feed = {"input_ids": np.array([e.ids for e in encoded], dtype=np.int64), "attention_mask": mask,
                    "token_type_ids": np.zeros_like(mask)}
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out[ids] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return out


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder()


# A question is off-topic if it is closer to one of these than to traffic rules.
OTHER_SUBJECTS = [
    "How do I register my address, residence permit or visa?", "How long does a visa take?", "What is the weather today?",
    "Where can I buy, sell or rent something?", "cooking recipe or restaurant recommendation",
    "taxes, salary, jobs and working hours", "bank account, contract or insurance prices", "learning a language",
    "rent, landlord and apartment", "train, bus or flight tickets and travel connections",
    "repairing a car, bike, computer or device", "My computer or phone does not work", "politics, history and geography facts",
    "Who is the president or chancellor?", "mathematics and science question", "Calculate a number", "write a poem, joke or letter",
    "traffic rules, tolls or vignettes in another country", "health insurance, doctor or medicine",
    "university, library, semester and exams", "which car or product should I choose", "opening hours and directions to a place",
    "general chat and small talk",
]
ON_TOPIC_MARGIN = 0.02   # how much closer to traffic rules a question must be
KEYWORD_WEIGHT = 0.004   # both values were chosen on the development questions (see README)
STOPWORDS = set("a an the i my me is are do does did to in on of for and or may can have has with if it when what how at am be "
                "someone from which much still there no not".split())


def tokenize(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class Search:
    def __init__(self, topics: list[dict], sections: list[dict], cache: Path | None = None):
        self.topics, self.sections = topics, sections
        # Each topic is found through its title, its example questions and its text.
        phrases = [(i, p) for i, t in enumerate(topics) for p in [t["title"], *t["ask"], f"{t['title']}. {t['text']}"]]
        examples = [(i, a) for i, t in enumerate(topics) for a in t["ask"]]
        laws = [f"{s['title']}. {s['text']}" for s in sections]
        parts = [[p for _, p in phrases], laws, OTHER_SUBJECTS]
        passages, queries = self._vectors([x for part in parts for x in part], [a for _, a in examples], cache)
        self.owner = np.array([i for i, _ in phrases])
        self.topic_vectors, self.section_vectors, self.other_vectors = np.split(
            passages, np.cumsum([len(part) for part in parts])[:-1])
        self.bm25 = BM25Okapi([tokenize(" ".join([t["title"], *t["ask"], t["text"]])) for t in topics])
        # Some topics look similar to almost every question. Measure that with the example questions
        # of all other topics, and subtract it later.
        meaning = self._meaning(queries)
        owner = np.array([i for i, _ in examples])
        self.usual = np.array([meaning[owner != i, i].mean() for i in range(len(topics))])

    @staticmethod
    def _vectors(passages: list[str], queries: list[str], cache: Path | None) -> tuple[np.ndarray, np.ndarray]:
        """Reading all laws takes a while, so the vectors are saved and reused until the texts change."""
        key = hashlib.sha256("\x00".join(passages + ["|"] + queries).encode()).hexdigest()
        if cache and cache.exists():
            with np.load(cache) as saved:
                if "key" in saved and str(saved["key"]) == key and "queries" in saved:
                    return saved["passages"], saved["queries"]
        result = embedder()(passages, "passage"), embedder()(queries, "query")
        if cache:
            np.savez(cache, key=key, passages=result[0], queries=result[1])
        return result

    def _meaning(self, vectors: np.ndarray) -> np.ndarray:
        """Similarity of every question (row) to every topic (column): best phrase and average phrase."""
        scores = vectors @ self.topic_vectors.T
        groups = [scores[:, self.owner == i] for i in range(len(self.topics))]
        return np.stack([(g.max(1) + g.mean(1)) / 2 for g in groups], axis=1)

    def __call__(self, question: str, top: int = 3) -> dict:
        q = embedder()([question], "query")
        ranking = (self._meaning(q)[0] - self.usual
                   + KEYWORD_WEIGHT * np.array(self.bm25.get_scores(tokenize(question))))
        margin = float((q @ self.topic_vectors.T).max() - (q @ self.other_vectors.T).max())
        laws = (q @ self.section_vectors.T)[0]
        return {"on_topic": margin >= ON_TOPIC_MARGIN, "margin": margin,
                "topics": [self.topics[i] for i in np.argsort(-ranking)[:top]],
                "sections": [self.sections[i] for i in np.argsort(-laws)[:5]]}
