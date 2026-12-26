# What should a long-running agent remember?

**A controlled comparison of memory strategies on AMA-Bench, where every strategy gets the same context budget.**

Agents that run for hundreds of steps cannot keep everything in their context window, so they need memory. But
recent work suggests that many memory systems do worse than simply giving the model more context.
[AMA-Bench](https://arxiv.org/abs/2602.22769) (UC San Diego, February 2026) found that most memory systems
score below a long-context baseline on real agent trajectories. [Proactive memory agents](https://arxiv.org/abs/2607.08716)
(July 2026) argue that the hard part is not storing and retrieving, but deciding *when* a memory should affect the
next action.

This project asks a narrower question that is cheap to test carefully: **with the same number of context tokens, what
should go into them?** The most recent steps, the steps that match the question, the steps the question names, or
notes the model wrote while it watched the agent work?

> **Status:** pipeline built and tested; results pending. The full experiment needs a capable model through an API
> (see "Run it"). Small local models on a laptop CPU are too slow for 24,000-token trajectories.

## Strategies

All strategies get the same budget (3,000 tokens by default) and keep the steps in their original order.

| Strategy | What goes into the context | Memory mechanism |
|---|---|---|
| `recent` | The last steps that fit | None (a truncated long context) |
| `bm25` | Steps that match the question's words | Keyword retrieval |
| `embed` | Steps that match the question's meaning (MiniLM) | Vector retrieval |
| `hybrid` | Both rankings merged with reciprocal rank fusion | Hybrid retrieval |
| `<any>+steps` | The steps the question names ("at Step 8") first, then the strategy fills the rest | Structured lookup |
| `notes` | Notes the model rewrote chunk by chunk while reading the trajectory, plus the named steps | Evolving memory |
| `full` | The whole trajectory | Long-context baseline (needs a long-context model) |

`+steps` is worth testing on its own: many AMA-Bench questions point to specific steps, and a regular expression that
fetches them costs nothing compared to an embedding model or a memory agent.

## Data and scoring

[AMA-Bench real-world open-ended QA](https://huggingface.co/datasets/AMA-bench/AMA-bench) (MIT licence): 208 agent
trajectories from six domains (Text-to-SQL, software engineering, web, games, embodied AI, open-world QA), 12 questions
each, 2,496 in total. The median trajectory is about 24,000 tokens; 85 are under 16,000.

- **Accuracy:** an LLM judge compares each answer with the reference answer (as in the paper, which uses Qwen3-32B).
- **F1:** word overlap with the reference, as a judge-free check.
- Results are reported by question type (A–D in the dataset) and by domain.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r ../mcp-agent-eval/requirements.txt

# any OpenAI-compatible API, e.g. OpenAI, a vLLM server, or Ollama on your own machine
export LLM_BASE_URL=https://api.openai.com/v1  LLM_API_KEY=...
python run_memory.py --answerer api:gpt-5-mini --strategies recent bm25 hybrid hybrid+steps notes full

# Ollama on a laptop (e.g. qwen2.5:7b), shorter trajectories only
export LLM_BASE_URL=http://localhost:11434/v1
python run_memory.py --answerer api:qwen2.5:7b --max-tokens 16000 --episodes 30

python run_memory.py --report      # -> results/RESULTS.md
pytest                             # checks the strategies without a model
```

Runs resume where they stopped. A full run is 2,496 questions per strategy plus one judge call each.

## Planned analysis

1. Accuracy per strategy at equal budget, overall, per question type and per domain.
2. Does `+steps` close most of the gap between retrieval and `full`?
3. Budget curve: 1,000 to 8,000 tokens. Where does each strategy stop improving?
4. Cost: tokens and model calls per question. `notes` costs one extra call per chunk of the trajectory.
5. Judge reliability: agreement of the LLM judge with a hand-graded sample of 100 answers.

## Files

| File | Content |
|---|---|
| `memory.py` | The strategies and the budget logic |
| `run_memory.py` | Runs the questions, judges the answers, writes the report |
| `tests/test_memory.py` | Budget, ordering, named-step lookup and F1, without a model |
