# On-call runbook assistant

**An alert fires at 3 a.m. Which runbook explains it, and what do I do first?**

Paste a Kubernetes alert or describe the problem in your own words. The assistant finds the matching runbook
and shows what the alert means, how to find the cause and how to fix it.

It runs on real data: 108 public runbooks of the Prometheus community and the 143 alert rules of
kube-prometheus. Your own documents (PDF, Markdown, text) can be added.

![Screenshot of the web interface](docs/screenshot.png)

## Why this problem

Google's SRE book says that preparing a playbook makes incident response
[roughly three times faster](https://sre.google/sre-book/introduction/) than improvising.
But the playbook only helps if the person on call finds the right page quickly. And a wrong command during an
outage makes things worse, so an assistant must not invent commands.

## How it works

```
alert or question
      |
   keyword search (BM25)  +  vector search (MiniLM, FAISS)
      |
   both rankings are merged (reciprocal rank fusion)
      |
   check: is the match good, weak or missing?
      |
   answer: the runbook text, or an LLM summary of it
      |
   command guard: an LLM answer with a command that is not in the runbook is thrown away
```

- **The exact alert name matters, but so does the meaning.** Keyword search finds `KubePodCrashLooping`,
  vector search understands "my pods keep restarting". That is why both are used.
- **It says when it is not sure.** Weak matches get a warning. Without a match there is no answer.
- **It also works without an LLM.** Then you see the original runbook sections.
- **Prometheus can call it directly.** `/alertmanager` accepts the standard Alertmanager webhook.

## Run it

You need git and Python 3.11 or newer. On a Mac, `uv` installs the right Python for this project only:

```bash
python3 -m pip install --user uv
python3 -m uv venv --seed --python 3.13 .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.download_data     # runbooks and alert rules
python -m src.indexer           # builds the search index, downloads the search model once (about 90 MB)
streamlit run src/ui.py         # web interface at http://localhost:8501
```

If Streamlit asks for an e-mail address the first time, press Return.

API: `uvicorn src.api:app --port 8001`, then open http://localhost:8001/docs.

```bash
curl -X POST localhost:8001/query -H 'Content-Type: application/json' \
     -d '{"question": "my pods keep restarting"}'
```

**Your own runbooks:** put PDF, Markdown or text files into `data/documents` and run `python -m src.indexer` again.

**With an LLM:** copy `.env.example` to `.env` and enter an Ollama, OpenAI or other compatible server.

## Results

`python eval/run_eval.py` repeats the benchmark. Each alert rule in kube-prometheus links to its runbook,
so the correct answer is known without manual labelling. One half of the alerts and questions was used to choose
the settings. These are the results for the other half:

| Right runbook found | Keyword | Vector | Combined (used) |
|---|---|---|---|
| 56 real alerts: first place | **91%** | 88% | 89% |
| 56 real alerts: top 3 | 95% | **96%** | **96%** |
| 15 informal questions: first place | 47% | 60% | **67%** |
| 15 informal questions: top 3 | 80% | 87% | **93%** |

- For real alert texts, the combined search is **not** better than simple keyword search. The gain is in questions
  written in normal language.
- All 12 questions on other subjects were rejected.
- A search took about 8 ms on the two-core test machine.
- The benchmark also found a problem in the public data: 27 of 126 alerts link to a runbook that does not exist.

`python -m pytest` runs 19 tests.

## Limits

- 15 informal questions are few, and they were written for this project with AI help. Treat those numbers as a rough sign.
- The quality of LLM answers has not been measured. Only the command guard is tested, with a simulated LLM.
- The guard compares commands with the sources. It can't tell whether a command from the runbook fits your situation.
- The assistant never runs commands.

## Data and licences

[prometheus-operator/runbooks](https://github.com/prometheus-operator/runbooks) and
[kube-prometheus](https://github.com/prometheus-operator/kube-prometheus), both Apache 2.0. They are downloaded in a
fixed version and are not part of this repository. Search model:
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0.

This project was built with the help of an AI assistant.
