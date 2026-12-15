"""Benchmark: python eval/run_eval.py   (no LLM needed)

Question: given only the text of a real Kubernetes alert, without its name, does the assistant
find the runbook that belongs to it? The answer key is not ours: kube-prometheus gives every
alert a link to its runbook.

A second set has 30 informal questions, written for this project ("pod keeps restarting all the time").

Both are split in two. The alerts are split by name. The "dev" half was used to choose the search method and the
thresholds. The "test" half was only scored at the end.
"""
import json
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.embedding_generator import embed_texts  # noqa: E402
from src.indexer import index_documents  # noqa: E402
from src.retriever import Retriever, tokenize  # noqa: E402

OFF_TOPIC = [  # should get "nothing found"
    "How do I bake sourdough bread?", "What is the weather in Ilmenau tomorrow?", "Our office printer is out of toner",
    "Who won the last football world cup?", "Write a birthday poem for my sister", "How much holiday do I have left this year?",
    "Translate good morning into French", "Which laptop should I buy for video editing?", "The coffee machine on floor 2 is broken",
    "When does the next train to Erfurt leave?", "What is the capital of Australia?", "How do I reset my email password?",
]


def load_alerts(runbooks: dict[str, str]) -> dict[str, list[dict]]:
    unique = {(a["name"], a["text"]): a for a in json.loads(config.ALERTS.read_text()) if a["text"]}
    names = sorted({name for name, _ in unique})
    split = {"dev": [], "test": []}
    for (name, _), alert in unique.items():
        split["dev" if names.index(name) % 2 == 0 else "test"].append({**alert, "runbook": runbooks.get(name.lower())})
    return split


def ranks(retriever: Retriever, alerts: list[dict], method: str) -> list[int]:
    out = []
    for a in alerts:
        if method == "hybrid":
            found = retriever.search(a["text"], top_k=len(retriever.by_source))
            ranking = [d["source"] for d in found["documents"]]
        elif method == "keyword":
            ranking = retriever._rank(retriever.bm25.get_scores(tokenize(a["text"])))
        else:
            scores, ids = retriever.index.search(embed_texts([a["text"]]), len(retriever.chunks))
            similarity = dict(zip(ids[0], scores[0]))
            ranking = retriever._rank([similarity[i] for i in range(len(retriever.chunks))])
        out.append(ranking.index(a["runbook"]) + 1 if a["runbook"] in ranking else 10**6)
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        index_documents(config.RUNBOOKS, store=Path(tmp))
        retriever = Retriever(Path(tmp))
    runbooks = {c["title"].lower(): c["source"] for c in retriever.chunks}
    runbooks |= {Path(s).stem.lower(): s for s in retriever.by_source}
    results = {}
    for half, alerts in load_alerts(runbooks).items():
        known = [a for a in alerts if a["runbook"]]
        unknown = [a for a in alerts if not a["runbook"]]
        results[half] = {"alerts": len(known), "methods": {}}
        for method in ("keyword", "vector", "hybrid"):
            r = ranks(retriever, known, method)
            results[half]["methods"][method] = {"first": st.mean(x == 1 for x in r), "top3": st.mean(x <= 3 for x in r),
                                                "MRR": st.mean(1 / x for x in r)}
        for label, group in (("with_runbook", known), ("without_runbook", unknown)):
            matches = [retriever.search(a["text"])["match"] for a in group]
            results[half][label] = {m: matches.count(m) for m in ("good", "weak", "none")}
    informal = json.loads((ROOT / "eval" / "informal_questions.json").read_text())
    for half, questions in informal.items():
        cases = [{"text": q["question"], "runbook": runbooks[q["runbook"].lower()]} for q in questions]
        results[half]["informal"] = {}
        for method in ("keyword", "vector", "hybrid"):
            r = ranks(retriever, cases, method)
            results[half]["informal"][method] = {"first": st.mean(x == 1 for x in r), "top3": st.mean(x <= 3 for x in r),
                                                 "MRR": st.mean(1 / x for x in r)}
    results["off_topic_refused"] = [sum(retriever.search(q)["match"] == "none" for q in OFF_TOPIC), len(OFF_TOPIC)]

    times = []
    for a in load_alerts(runbooks)["test"]:
        start = time.perf_counter()
        retriever.search(a["text"])
        times.append((time.perf_counter() - start) * 1000)
    results["median_ms"] = round(st.median(times), 1)
    names = {a["name"] for a in json.loads(config.ALERTS.read_text())}
    results["dead_links"] = sorted(n for n in names if n.lower() not in runbooks)

    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    for half in ("dev", "test"):
        print(f"\n{half}: {results[half]['alerts']} alerts that have a runbook")
        for title, group in (("alert texts", "methods"), ("informal questions", "informal")):
            print(f"  {title}")
            for method, m in results[half][group].items():
                print(f"    {method:8} right one first {m['first']:.0%}   in top 3 {m['top3']:.0%}   MRR {m['MRR']:.2f}")
        print(f"  match labels with a runbook: {results[half]['with_runbook']}, without one: {results[half]['without_runbook']}")
    print(f"\nOff-topic questions refused: {results['off_topic_refused'][0]} of {results['off_topic_refused'][1]}")
    print(f"Median search time: {results['median_ms']} ms")
    print(f"Alerts whose runbook does not exist: {len(results['dead_links'])} of {len(names)}")


if __name__ == "__main__":
    main()
