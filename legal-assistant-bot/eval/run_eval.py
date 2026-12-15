"""Benchmark: python eval/run_eval.py   (no LLM needed)

The questions were written for this project. The "dev" half was used to choose the search method.
The "test" half and the questions in other languages were only scored at the end.
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import config  # noqa: E402

config.LLM_BASE_URL = ""  # keep the benchmark repeatable

from src.calculators import read_speeding  # noqa: E402
from src.inference import Assistant  # noqa: E402
from src.retrieval import embedder, tokenize  # noqa: E402


def measure(search, cases: list[dict]) -> dict:
    """Compare the search that is used with simpler ones."""
    ids = [t["id"] for t in search.topics]
    vectors = embedder()([c["question"] for c in cases], "query")
    meaning = vectors @ search.topic_vectors.T
    methods = {"Keyword search": [], "Vector search": [], "Combined (used)": []}
    for i, case in enumerate(cases):
        target = ids.index(case["topic"])
        keyword = np.array(search.bm25.get_scores(tokenize(case["question"])))
        vector = np.array([meaning[i][search.owner == t].max() for t in range(len(ids))])
        for name, scores in (("Keyword search", keyword), ("Vector search", vector)):
            methods[name].append(1 + int((scores > scores[target]).sum()) if scores[target] > 0 else 999)
        found = [t["id"] for t in search(case["question"], top=len(ids))["topics"]]
        methods["Combined (used)"].append(found.index(case["topic"]) + 1)
    return {name: {"first": st.mean(r == 1 for r in ranks), "top3": st.mean(r <= 3 for r in ranks)}
            for name, ranks in methods.items()}


def main() -> None:
    assistant = Assistant()
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    speeding = json.loads((ROOT / "eval" / "speeding_questions.json").read_text())
    results = {"law_version": assistant.law["version"]}
    for name in ("dev", "test", "test_other_languages"):
        results[name] = {"questions": len(questions[name]), "methods": measure(assistant.search, questions[name]),
                         "wrongly_rejected": sum(not assistant.search(q["question"])["on_topic"] for q in questions[name])}
    for half in ("dev", "test"):
        off = questions[f"off_topic_{half}"]
        results[half]["off_topic_rejected"] = [sum(assistant.answer(q)["kind"] == "not_found" for q in off), len(off)]
        right = 0
        for q in speeding[half]:
            got = read_speeding(q["question"])
            right += (got is None) if q["over"] is None else got == {k: q[k] for k in ("over", "place", "vehicle")}
        results[half]["speeding_understood"] = [right, len(speeding[half])]
    times = []
    for q in questions["test"]:
        start = time.perf_counter()
        assistant.answer(q["question"])
        times.append((time.perf_counter() - start) * 1000)
    results["median_ms"] = round(st.median(times), 1)
    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=1) + "\n")

    for name in ("dev", "test", "test_other_languages"):
        r = results[name]
        print(f"\n{name}: {r['questions']} questions, {r['wrongly_rejected']} wrongly rejected as off-topic")
        for method, m in r["methods"].items():
            print(f"  {method:16} right topic first {m['first']:.0%}   in top 3 {m['top3']:.0%}")
        if "off_topic_rejected" in r:
            print(f"  off-topic questions rejected: {r['off_topic_rejected'][0]} of {r['off_topic_rejected'][1]}")
            print(f"  speeding questions understood: {r['speeding_understood'][0]} of {r['speeding_understood'][1]}")
    print(f"\nMedian answer time: {results['median_ms']} ms")


if __name__ == "__main__":
    main()
