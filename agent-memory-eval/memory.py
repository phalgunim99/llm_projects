"""Memory strategies for answering questions about a long agent trajectory, all under the same token budget.

  recent    the last steps that fit the budget (what a truncated long-context agent would see)
  bm25      the steps that best match the question by keywords
  embed     the steps that best match the question by meaning (MiniLM embeddings)
  hybrid    bm25 and embed merged with reciprocal rank fusion
  +steps    any strategy can add the steps the question names explicitly ("at Step 8"), which AMA-Bench questions
            often do; this tests a cheap, structured lookup against pure retrieval
  notes     a running state summary written by the model chunk by chunk while it "lives through" the trajectory,
            plus the steps the question names (an evolving-memory approach, close in spirit to AMA-Agent and to
            proactive memory agents)
  full      the whole trajectory (the long-context baseline; only for models with a long context window)
"""
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi


def tokens(text: str) -> int:
    return len(text) // 4  # rough count, good enough for budgets


def step_text(i: int, step: dict, limit: int = 1500) -> str:
    obs = step.get("observation") or ""
    obs = obs if len(obs) <= limit else obs[:limit] + " [...]"
    return f"Step {i}\nAction: {step.get('action', '')}\nObservation: {obs}"


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def named_steps(question: str, n: int) -> list[int]:
    found = set()
    for a, b in re.findall(r"steps?\s+(\d+)(?:\s*(?:-|–|to|and)\s*(\d+))?", question, re.I):
        lo, hi = int(a), int(b or a)
        found.update(range(max(0, lo - 1), min(n, max(lo, hi) + 2)))  # include one step around each named step
    return sorted(found)


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")


def _embed(texts: list[str]) -> np.ndarray:
    v = np.array(list(_embedder().embed(texts)), dtype=np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def rank(strategy: str, question: str, steps: list[str], cache: dict) -> list[int]:
    if strategy == "bm25":
        if "bm25" not in cache:
            cache["bm25"] = BM25Okapi([words(s) for s in steps])
        return list(np.argsort(-cache["bm25"].get_scores(words(question))))
    if strategy == "embed":
        if "emb" not in cache:
            cache["emb"] = _embed(steps)
        return list(np.argsort(-(cache["emb"] @ _embed([question])[0])))
    if strategy == "hybrid":
        points = {}
        for r in (rank("bm25", question, steps, cache), rank("embed", question, steps, cache)):
            for pos, i in enumerate(r):
                points[i] = points.get(i, 0) + 1 / (60 + pos)
        return sorted(points, key=lambda i: -points[i])
    if strategy == "recent":
        return list(range(len(steps) - 1, -1, -1))
    raise ValueError(strategy)


def build_context(strategy: str, question: str, trajectory: list[dict], budget: int, cache: dict,
                  notes: str | None = None) -> str:
    steps = [step_text(i, s) for i, s in enumerate(trajectory)]
    if strategy == "full":
        return "\n\n".join(steps)
    base, _, extra = strategy.partition("+")
    chosen, used = [], 0
    if notes is not None:
        used += tokens(notes)
    if extra == "steps" or base == "notes":
        for i in named_steps(question, len(steps)):
            if used + tokens(steps[i]) <= budget:
                chosen.append(i)
                used += tokens(steps[i])
    if base != "notes":
        for i in rank(base, question, steps, cache):
            if i in chosen:
                continue
            if used + tokens(steps[i]) > budget:
                if base == "recent" or used > budget * 0.9:  # "recent" must stay one unbroken stretch of steps
                    break
                continue
            chosen.append(int(i))
            used += tokens(steps[i])
    body = "\n\n".join(steps[i] for i in sorted(chosen))  # keep the original order of events
    return (f"Your notes from watching the whole trajectory:\n{notes}\n\nSelected steps:\n{body}" if notes is not None
            else body)


NOTES_PROMPT = (
    "You are watching an AI agent work on a task, a few steps at a time. Keep short, factual notes that will let you "
    "answer questions later: the current state, what changed and why, goals reached or failed, repeated or wasted "
    "actions, and important values. Rewrite the whole notes text each time, under 250 words, always with step numbers."
)


def write_notes(backend, task: str, trajectory: list[dict], chunk_tokens: int = 2000) -> str:
    """Builds evolving notes chunk by chunk (one model call per chunk)."""
    notes, chunk = "(none yet)", []
    steps = [step_text(i, s, limit=800) for i, s in enumerate(trajectory)]
    for i, s in enumerate(steps):
        chunk.append(s)
        if sum(map(tokens, chunk)) >= chunk_tokens or i == len(steps) - 1:
            reply = backend.chat([{"role": "system", "content": NOTES_PROMPT},
                                  {"role": "user", "content": f"Task of the agent: {task}\n\nYour notes so far:\n{notes}"
                                                              f"\n\nNew steps:\n" + "\n\n".join(chunk)}], [])
            notes, chunk = reply["content"].strip() or notes, []
    return notes
