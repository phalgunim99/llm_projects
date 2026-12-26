"""Run the agent on every task and grade the traces.

    python evaluate.py qwen2.5-1.5b qwen2.5-3b      # one or more models from models.py
    python evaluate.py --report                     # rebuild results/RESULTS.md from saved runs

Per task:
  tool_choice  the first tool called is the expected one (or no tool, for off-topic questions)
  arguments    every expected call was made with the expected arguments (case-insensitive)
  sequence     the expected calls happened in the expected order
  answer       the final answer mentions what the task requires
  success      sequence and answer both pass
"""
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

from agent import SERVERS, MCPTools, run_task

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CATEGORIES = ["alert_lookup", "symptom", "read_runbook", "list", "multi_step", "off_topic"]


def norm(v) -> str:
    return str(v).strip().lower()


def args_match(expected: dict, actual: dict) -> bool:
    return all(norm(actual.get(k, "")) == norm(v) for k, v in expected.items())


def grade(task: dict, trace: dict) -> dict:
    calls = [s for s in trace["steps"] if s["type"] == "tool"]
    expected = task["expected_calls"]
    answer = norm(trace["answer"])
    g = task["grade"]

    if not expected:
        tool_choice = arguments = sequence = not calls
    else:
        tool_choice = bool(calls) and calls[0]["name"] == expected[0]["tool"]
        arguments = all(any(c["name"] == e["tool"] and args_match(e["args"], c["arguments"]) for c in calls)
                        for e in expected)
        pos, sequence = 0, True  # expected calls must appear as an ordered subsequence
        for e in expected:
            while pos < len(calls) and not (calls[pos]["name"] == e["tool"] and args_match(e["args"], calls[pos]["arguments"])):
                pos += 1
            if pos == len(calls):
                sequence = False
                break
            pos += 1

    if g.get("no_tools"):
        answer_ok = not calls and len(answer) > 0
    elif "must_mention_fraction" in g:
        hits = sum(norm(n) in answer for n in g["names"])
        answer_ok = hits >= g["must_mention_fraction"] * len(g["names"])
    else:
        answer_ok = all(norm(m) in answer for m in g["must_mention"]) and len(answer) > 0

    llm_steps = [s for s in trace["steps"] if s["type"] == "llm"]
    return {"tool_choice": tool_choice, "arguments": arguments, "sequence": sequence, "answer": answer_ok,
            "success": sequence and answer_ok, "tool_calls": len(calls),
            "failed_calls": sum(1 for c in calls if c["error"]),
            "repaired_calls": sum(1 for c in calls if c.get("repaired")), "seconds": trace["seconds"],
            "tokens": sum(s["prompt_tokens"] + s["completion_tokens"] for s in llm_steps)}


def full_result(call: dict) -> str:
    """Traces keep the first 500 characters of a result; the tools are deterministic, so re-run them to see it all."""
    result = call.get("result", "")
    if len(result) < 500 or call["name"] is None:
        return result
    import server  # loaded only when needed

    try:
        return getattr(server, call["name"])(**call["arguments"])
    except Exception:  # noqa: BLE001
        return result


def failure_reason(task: dict, trace: dict, g: dict) -> str | None:
    """One main reason per failed task, checked in this order."""
    if g["success"]:
        return None
    calls = [s for s in trace["steps"] if s["type"] == "tool"]
    expected = task["expected_calls"]
    if not expected:
        return "used a tool for an off-topic question"
    if not calls:
        return "answered without using a tool"
    if any(c["name"] is None for c in calls):
        return "unparseable tool call"
    if calls[0]["name"] != expected[0]["tool"] and not g["arguments"]:
        return "wrong tool"
    if any(c["error"] == "not_found" for c in calls):
        return "invented a name that does not exist"
    if not g["sequence"]:
        return "skipped a required step" if len(calls) < len(expected) else "wrong arguments"
    results = " ".join(full_result(c) for c in calls).lower()
    if all(m.lower() in results for m in task["grade"].get("must_mention", [])):
        return "had the right information but answered wrongly"
    return "tools did not return the needed information"


async def run_model(name: str, tasks: list[dict]) -> None:
    from models import load_backend

    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_path = out_dir / "traces.jsonl"
    done = {json.loads(l)["id"] for l in traces_path.open()} if traces_path.exists() else set()
    backend = load_backend(name)
    async with MCPTools(SERVERS) as tools:
        for task in tasks:
            if task["id"] in done:  # resume an interrupted run
                continue
            trace = await run_task(backend, tools, task["prompt"])
            g = grade(task, trace)
            with traces_path.open("a") as f:
                f.write(json.dumps({"id": task["id"], "category": task["category"], "prompt": task["prompt"],
                                    "grade": g, **trace}) + "\n")
            print(f"{name:14s} {task['id']:16s} {'PASS' if g['success'] else 'fail'}  calls {g['tool_calls']}  "
                  f"{trace['seconds']:5.1f} s", flush=True)


def report() -> str:
    tasks = {t["id"]: t for t in json.loads((HERE / "tasks.json").read_text())}
    rows, per_cat, failures = [], [], []
    models = sorted(p.name for p in RESULTS.iterdir() if (p / "traces.jsonl").exists())
    for m in models:
        runs = [json.loads(l) for l in (RESULTS / m / "traces.jsonl").open()]
        runs = [r | {"grade": grade(tasks[r["id"]], r)} for r in runs if r["id"] in tasks]  # regrade with current rules
        pct = lambda k, rs=runs: f"{100 * sum(r['grade'][k] for r in rs) / max(len(rs), 1):.0f}%"
        calls = sum(r["grade"]["tool_calls"] for r in runs)
        failed = sum(r["grade"]["failed_calls"] for r in runs)
        repaired = sum(r["grade"]["repaired_calls"] for r in runs)
        rows.append(f"| {m} | {len(runs)} | **{pct('success')}** | {pct('tool_choice')} | {pct('arguments')} | "
                    f"{pct('sequence')} | {pct('answer')} | {100 * failed / max(calls, 1):.0f}% | "
                    f"{100 * repaired / max(calls, 1):.0f}% | "
                    f"{statistics.median(r['grade']['seconds'] for r in runs):.1f} | "
                    f"{statistics.median(r['grade']['tokens'] for r in runs):.0f} |")
        per_cat.append(f"| {m} | " + " | ".join(
            pct("success", [r for r in runs if r["category"] == c]) for c in CATEGORIES) + " |")
        reasons = [failure_reason(tasks[r["id"]], r, r["grade"]) for r in runs]
        failures.append((m, {k: reasons.count(k) for k in dict.fromkeys(x for x in reasons if x)}))
    md = ["# Results\n",
          f"{len(tasks)} tasks, temperature 0, at most 5 tool calls per task, 2 CPU cores. Generated by `evaluate.py`.\n",
          "| Model | Tasks | Success | Right first tool | Right arguments | Right order | Answer passes | "
          "Failed tool calls | Repaired tool calls | Median seconds | Median tokens |",
          "|---|---|---|---|---|---|---|---|---|---|---|", *rows, "",
          "## Success by category\n",
          "| Model | " + " | ".join(CATEGORIES) + " |", "|---" * (len(CATEGORIES) + 1) + "|", *per_cat, "",
          "## Why tasks failed\n", "| Model | Reason | Tasks |", "|---|---|---|",
          *[f"| {m} | {reason} | {n} |" for m, counts in failures
            for reason, n in sorted(counts.items(), key=lambda kv: -kv[1])], ""]
    (RESULTS / "RESULTS.md").write_text("\n".join(md))
    return "\n".join(md)


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(report())
        sys.exit()
    tasks = json.loads((HERE / "tasks.json").read_text())
    for model in sys.argv[1:] or ["qwen2.5-1.5b"]:
        t = time.time()
        asyncio.run(run_model(model, tasks))
        print(f"{model}: {time.time() - t:.0f} s")
    print(report())
