"""Compare memory strategies on AMA-Bench (real-world open-ended QA, 208 trajectories, 2,496 questions).

    python run_memory.py --answerer api:gpt-5-mini --judge api:gpt-5-mini --strategies recent bm25 hybrid+steps notes
    python run_memory.py --answerer qwen2.5-3b --judge qwen2.5-3b --episodes 1 --max-tokens 16000   # small local smoke test
    python run_memory.py --report

Models are named as in ../mcp-agent-eval/models.py ("qwen2.5-3b" runs locally, "api:<model>" uses LLM_BASE_URL and
LLM_API_KEY for any OpenAI-compatible API). Every strategy gets the same context budget (--budget tokens), so the
comparison is about what goes into the context, not how much.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mcp-agent-eval"))
from models import load_backend  # noqa: E402

from memory import build_context, write_notes  # noqa: E402

RESULTS = HERE / "results"
ANSWER_PROMPT = ("Answer the question about the agent trajectory below, using only the information given. "
                 "Be specific and brief (at most 3 sentences). If the information is not there, say so.")
JUDGE_PROMPT = ("You grade answers to questions about an AI agent's trajectory. Compare the candidate answer with the "
                "reference answer. Reply with exactly one word: CORRECT if the candidate gives the same key facts and "
                "conclusion as the reference (wording may differ), otherwise INCORRECT.")


def load_episodes(max_tokens: int, limit: int | None, domains: list[str] | None) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("AMA-bench/AMA-bench", "test/open_end_qa_set.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r["total_tokens"] <= max_tokens and (not domains or r["domain"] in domains)]
    rows.sort(key=lambda r: (r["domain"], r["episode_id"]))
    if limit:  # spread the episodes over the domains instead of taking the first ones
        by_domain = defaultdict(list)
        for r in rows:
            by_domain[r["domain"]].append(r)
        rows = [r for i in range(limit) for d in sorted(by_domain) if i < len(by_domain[d]) for r in [by_domain[d][i]]][:limit]
    return rows


def token_f1(pred: str, ref: str) -> float:
    p, r = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not p or not r or not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def judge(backend, question: str, reference: str, answer: str) -> bool:
    reply = backend.chat([{"role": "system", "content": JUDGE_PROMPT},
                          {"role": "user", "content": f"Question: {question}\n\nReference answer: {reference}\n\n"
                                                      f"Candidate answer: {answer}"}], [])
    return reply["content"].strip().upper().startswith("CORRECT")


def run(args) -> None:
    answerer = load_backend(args.answerer)
    grader = answerer if args.judge == args.answerer else load_backend(args.judge)
    out = RESULTS / f"{args.answerer.replace(':', '_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["question_uuid"], r["strategy"]) for r in map(json.loads, out.open())} if out.exists() else set()
    for ep in load_episodes(args.max_tokens, args.episodes, args.domains):
        cache, notes = {}, None
        for strategy in args.strategies:
            if strategy == "notes" and notes is None and any((q["question_uuid"], "notes") not in done for q in ep["qa_pairs"]):
                notes = write_notes(answerer, ep["task"], ep["trajectory"])
            for qa in ep["qa_pairs"][: args.questions]:
                if (qa["question_uuid"], strategy) in done:
                    continue
                context = build_context(strategy, qa["question"], ep["trajectory"], args.budget, cache,
                                        notes if strategy == "notes" else None)
                reply = answerer.chat([{"role": "system", "content": ANSWER_PROMPT},
                                       {"role": "user", "content": f"Task of the agent: {ep['task']}\n\n{context}\n\n"
                                                                   f"Question: {qa['question']}"}], [])
                answer = reply["content"].strip()
                row = {"episode_id": ep["episode_id"], "domain": ep["domain"], "question_uuid": qa["question_uuid"],
                       "type": qa["type"], "strategy": strategy, "answer": answer, "reference": qa["answer"],
                       "correct": judge(grader, qa["question"], qa["answer"], answer),
                       "f1": round(token_f1(answer, qa["answer"]), 3), "context_tokens": reply["prompt_tokens"]}
                with out.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{ep['domain']:12s} ep {ep['episode_id']:<4} {strategy:13s} type {qa['type']}  "
                      f"{'correct' if row['correct'] else 'wrong  '}  F1 {row['f1']:.2f}", flush=True)


def report() -> str:
    md = ["# Results\n", "Accuracy is the share of answers the judge model marked correct; F1 is word overlap with the "
                         "reference. AMA-Bench question types A–D are reported as in the dataset.\n"]
    for f in sorted(RESULTS.glob("*.jsonl")):
        rows = [json.loads(l) for l in f.open()]
        strategies = list(dict.fromkeys(r["strategy"] for r in rows))
        types = sorted({r["type"] for r in rows})
        md += [f"## {f.stem}\n", f"{len({r['episode_id'] for r in rows})} trajectories, "
                                 f"{len({r['question_uuid'] for r in rows})} questions.\n",
               "| Strategy | Accuracy | F1 | " + " | ".join(f"Type {t}" for t in types) + " | Median context tokens |",
               "|---" * (len(types) + 4) + "|"]
        for s in strategies:
            rs = [r for r in rows if r["strategy"] == s]
            acc = lambda rr: f"{100 * sum(r['correct'] for r in rr) / len(rr):.0f}%" if rr else "–"
            ctx = sorted(r["context_tokens"] for r in rs)[len(rs) // 2]
            md.append(f"| {s} | {acc(rs)} | {sum(r['f1'] for r in rs) / len(rs):.2f} | "
                      + " | ".join(acc([r for r in rs if r["type"] == t]) for t in types) + f" | {ctx} |")
        md.append("")
    (RESULTS / "RESULTS.md").write_text("\n".join(md))
    return "\n".join(md)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--answerer", default="qwen2.5-3b")
    p.add_argument("--judge", default=None, help="defaults to the answerer")
    p.add_argument("--strategies", nargs="+", default=["recent", "bm25", "hybrid", "hybrid+steps", "notes"])
    p.add_argument("--budget", type=int, default=3000, help="context tokens per question for every strategy")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--questions", type=int, default=12, help="questions per episode (AMA-Bench has 12)")
    p.add_argument("--max-tokens", type=int, default=200_000, help="skip trajectories longer than this")
    p.add_argument("--domains", nargs="*")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    a.judge = a.judge or a.answerer
    if not a.report:
        run(a)
    print(report())
