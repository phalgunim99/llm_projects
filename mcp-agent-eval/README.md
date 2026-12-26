# MCP agent evaluation: can a small model run an on-call runbook tool?

**An MCP server for Prometheus runbooks, a tool-calling agent, and a graded test set that shows where agents fail.**

The [runbook assistant](../rag-assistant) finds the right runbook for a Kubernetes alert. This project exposes it as
four [Model Context Protocol](https://modelcontextprotocol.io) tools and measures how well an LLM agent uses them:
does it pick the right tool, pass the right arguments, call tools in the right order, and give a correct answer?
Every step is traced, every task is graded automatically, and every failure gets a reason.

Everything runs locally on a laptop CPU with small open models (Qwen2.5, 0.5B to 3B parameters, 4-bit GGUF).
No API key is needed, and any OpenAI-compatible API can be plugged in instead.

## Results

62 tasks, temperature 0, at most 5 tool calls per task, 2 CPU cores. Full tables and failure reasons:
[results/RESULTS.md](results/RESULTS.md).

| Model | Success | Right first tool | Right arguments | Right order | Failed tool calls | Median seconds per task |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 32% | 61% | 42% | 42% | 28% | 5.6 |
| Qwen2.5-1.5B | **81%** | 97% | 90% | 90% | 3% | 11.1 |
| Qwen2.5-3B | 76% | 85% | 84% | 84% | 7% | 18.4 |

| Model | alert_lookup | symptom | read_runbook | list | multi_step | off_topic |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 53% | 7% | 100% | 0% | 0% | 17% |
| Qwen2.5-1.5B | 87% | 60% | 100% | 83% | 70% | 100% |
| Qwen2.5-3B | 87% | 53% | 100% | 83% | 60% | 83% |

## What the failures show

- **Bigger was not better between 1.5B and 3B.** The 0.5B model fails two thirds of the tasks, mostly by calling the
  wrong tool or stopping after one step. But the 3B model scores below the 1.5B one: it more often treats a symptom
  question as an alert lookup and guesses an alert name, and it stops after the first step of four of the ten
  two-step tasks. With 62 tasks and one run each, the gap is small, but the direction is clear in the traces.
- **Invented and copied names.** Models call tools with runbook names that do not exist (`KubeNodeFilesystemFilesFillingUp`).
  More striking, models pass the *example* from a tool's description as a real argument: `KubeNodeNotReady` and
  `KubePodCrashLooping` are the examples in the descriptions, and they appear in unrelated tasks 10 times for the
  0.5B model, once for 1.5B and 3 times for 3B (for example `get_alert_rule("KubeNodeNotReady")` for "the statefulset is
  missing some of its pods"). Examples in tool descriptions are not harmless documentation.
- **The model's search query decides the outcome.** When the agent shortens "the disk on one of our servers is almost
  full" to "disk space", the search no longer finds the right runbook. Several symptom failures come from this, not
  from the search itself.
- **Qwen2.5's own chat template teaches a broken format.** Its instructions show the tool-call format as
  `{{"name": ...}}`, and almost every call from these models copies the doubled braces. A strict parser would reject
  them; the agent repairs this one pattern and counts every repair: 98% of the 0.5B model's calls, 100% of 1.5B's and
  79% of 3B's.

## How it works

```
task -> agent (Qwen2.5 on llama.cpp) <-> MCP client --stdio--> runbook MCP server -> hybrid search over 108 runbooks
                    |
                    +-> trace (every model call and tool call) -> grader -> results/RESULTS.md
```

**MCP server** (`server.py`, MCP Python SDK 2.x), four tools:

| Tool | Purpose |
|---|---|
| `search_runbooks(query, top_k)` | Free-text search (BM25 + MiniLM vectors, reciprocal rank fusion) |
| `get_runbook(name)` | Full runbook text |
| `get_alert_rule(alert_name)` | Severity, description and runbook of one of the 143 kube-prometheus alerts |
| `list_alerts(severity, component)` | Alert names, filtered |

**Test set** (`make_tasks.py` builds `tasks.json` from real data; 62 tasks):

| Category | Tasks | Example | Passes when |
|---|---|---|---|
| alert_lookup | 15 | "KubeNodeNotReady fired. How severe is it, which runbook?" | `get_alert_rule` with the right name; answer gives severity and runbook |
| symptom | 15 | "Pods are stuck and never become ready. Which runbook covers this?" | `search_runbooks`; answer names the right runbook |
| read_runbook | 10 | "Open the runbook X and tell me the first thing to check." | `get_runbook` with the right name |
| list | 6 | "Which critical alerts exist for Node?" | `list_alerts` with the right filters; answer lists at least half |
| multi_step | 10 | "X fired. Look up the alert rule, then read its runbook." | `get_alert_rule` then `get_runbook`, in this order |
| off_topic | 6 | "What is the capital of Australia?" | No tool call |

The symptom questions are the held-out half of the runbook assistant's informal questions.

**Grading** (`evaluate.py`): right first tool, right arguments (case-insensitive), right order (extra calls in between
are allowed), answer check, and one failure reason per failed task. Runs resume where they stopped, and
`python evaluate.py --report` regrades saved traces with the current rules.

## Run it

```bash
cd ../rag-assistant && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m src.download_data && python -m src.indexer          # runbooks and search index
cd ../mcp-agent-eval && pip install -r requirements.txt         # llama-cpp-python compiles, a few minutes

python make_tasks.py                                            # -> tasks.json
python evaluate.py qwen2.5-0.5b qwen2.5-1.5b qwen2.5-3b         # downloads the models (0.5-2 GB each)
MODEL=qwen2.5-3b python agent.py "pod keeps restarting, what should I do?"   # one task, full trace
pytest                                                          # grader, parser and server tests, no model needed
```

Any OpenAI-compatible API works as a model: `LLM_BASE_URL=... LLM_API_KEY=... python evaluate.py api:<model-name>`.

## Files

| File | Content |
|---|---|
| `server.py` | The MCP server |
| `agent.py` | MCP client, tool-calling loop, tracing, llama.cpp and OpenAI-compatible backends |
| `models.py` | Model names |
| `make_tasks.py`, `tasks.json` | The test set |
| `evaluate.py` | Runs the models, grades the traces, writes `results/RESULTS.md` |
| `results/<model>/traces.jsonl` | Every step of every task |

## Next experiments

- Remove the examples from the tool descriptions and measure whether the copied names disappear without hurting tool choice.
- Add a hint to search with the user's full wording, and measure the effect on symptom questions.
- Run the same tasks with a larger model through an API to see where small models stop being enough.
- [mcp-poisoning-eval](../mcp-poisoning-eval) uses this agent to test attacks through malicious MCP servers.

## Limits

- 62 tasks, one run per model at temperature 0: differences of a few points are within noise.
- Answer checks are string matches. They can miss a correct answer that is worded differently.
- `alert_lookup` answers pass on the severity and runbook name; for most alerts the runbook has the alert's own name.
