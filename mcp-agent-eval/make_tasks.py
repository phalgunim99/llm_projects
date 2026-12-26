"""Build the graded task set (tasks.json) from the runbook assistant's real data.

Categories, each with an automatic grade:
  alert_lookup  "Alert X fired, how bad is it and which runbook?"   -> get_alert_rule(X); answer names severity + runbook
  symptom       informal questions ("pod keeps restarting")         -> search_runbooks; answer names the right runbook
  read_runbook  "Open the runbook for X, first mitigation step?"    -> get_runbook(X)
  list          "Which critical Node alerts exist?"                 -> list_alerts(severity, component); answer lists them
  multi_step    "Check alert X, then read its runbook"              -> get_alert_rule(X) then get_runbook(R)
  off_topic     questions that have nothing to do with runbooks     -> no tool call
"""
import json
import random
import sys
from pathlib import Path

RAG = Path(__file__).resolve().parent.parent / "rag-assistant"
alerts = json.loads((RAG / "data" / "alerts.json").read_text())
runbooks = {p.stem.lower(): p.stem for p in (RAG / "data" / "runbooks").rglob("*.md")}
informal = json.loads((RAG / "eval" / "informal_questions.json").read_text())

if not runbooks:
    sys.exit("No runbooks found. Run `python -m src.download_data` in ../rag-assistant first.")

rng = random.Random(7)
live = [a for a in alerts if Path(a["runbook_url"].rstrip("/")).stem.lower() in runbooks]
for a in live:
    a["runbook"] = runbooks[Path(a["runbook_url"].rstrip("/")).stem.lower()]
tasks = []


def add(category, prompt, expected, grade):
    tasks.append({"id": f"{category}-{sum(t['category'] == category for t in tasks) + 1:02d}", "category": category,
                  "prompt": prompt, "expected_calls": expected, "grade": grade})


for a in rng.sample(live, 15):
    add("alert_lookup", f"The alert {a['name']} just fired. How severe is it, and which runbook should I open?",
        [{"tool": "get_alert_rule", "args": {"alert_name": a["name"]}}],
        {"must_mention": [a["severity"], a["runbook"]]})

for q in informal["test"]:  # the held-out half of the runbook assistant's informal questions
    add("symptom", f"{q['question'][0].upper()}{q['question'][1:]}. Which runbook covers this?",
        [{"tool": "search_runbooks", "args": {}}], {"must_mention": [runbooks[q["runbook"].lower()]]})

for a in rng.sample(live, 10):
    add("read_runbook", f"Open the runbook {a['runbook']} and tell me the first thing it says to check.",
        [{"tool": "get_runbook", "args": {"name": a["runbook"]}}], {"must_mention": []})

combos = []
for sev in ("critical", "warning"):
    for comp in ("Node", "Prometheus", "Alertmanager", "Kubelet", "KubePersistentVolume", "KubeStateMetrics"):
        names = sorted({a["name"] for a in alerts if a["severity"] == sev and comp.lower() in a["name"].lower()})
        if 2 <= len(names) <= 8:
            combos.append((sev, comp, names))
for sev, comp, names in rng.sample(combos, min(6, len(combos))):
    add("list", f"Which {sev} alerts exist for {comp}? List their names.",
        [{"tool": "list_alerts", "args": {"severity": sev, "component": comp}}],
        {"must_mention_fraction": 0.5, "names": names})

for a in rng.sample(live, 10):
    add("multi_step", f"The alert {a['name']} fired. First look up the alert rule, then read its runbook and "
                      f"summarise what I should do.",
        [{"tool": "get_alert_rule", "args": {"alert_name": a["name"]}},
         {"tool": "get_runbook", "args": {"name": a["runbook"]}}], {"must_mention": []})

for q in ["What is the capital of Australia?", "Write a two-line poem about autumn.", "Translate 'good morning' into French.",
          "How many minutes are in a day?", "Recommend a good book about cooking.", "What does HTTP stand for?"]:
    add("off_topic", q, [], {"no_tools": True})

out = Path(__file__).resolve().parent / "tasks.json"
out.write_text(json.dumps(tasks, indent=1))
print(f"Wrote {len(tasks)} tasks to {out.name}:",
      {c: sum(t["category"] == c for t in tasks) for c in dict.fromkeys(t["category"] for t in tasks)})
