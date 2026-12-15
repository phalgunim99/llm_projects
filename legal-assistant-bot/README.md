# German traffic rules assistant

**Can I drive here with my Indian licence? What does it cost to hold a phone at a red light?**

Ask about German traffic law in English, German or another language. The answer is in plain English, with the official
German text next to it. Every fine, point and driving ban is read from the official catalogue by code.

![Screenshot of the web interface](docs/screenshot.png)

## Why this problem

People who move to Germany must follow rules that are only binding in German. Some mistakes are expensive. For example,
a licence from outside the EU is valid for only six months after moving here, and driving after that is a crime.

Chatbots answer such questions fluently, but they can invent a fine or use an old one. Here, an invented number is a
wrong answer, so numbers never come from a language model.

## How it works

```
question
   |
 filter         refuses help with avoiding police checks or forging documents
   |
 speeding?      -> official speeding table
 licence?       -> official country list (FeV annex 11)
 other rules    -> multilingual search over 44 topics and 516 sections of law
   |
 explanation    fines are filled in from the catalogue: "{246.1}" becomes "€100 and 1 point"
   |
 optional LLM   answers in the language of the question
   |
 number check   an LLM answer with a number or section that is not in the sources is thrown away
```

`src/data_preprocessing.py` turns the XML files of five laws (StVO, BKatV, StVG, FeV, eKFV) into 516 sections, 555 fines,
28 speeding rows and 86 entries for foreign licences. The explanations in `topics.json` contain no amounts, only
catalogue numbers. If the law changes, the amounts change with it.

## Run it

You need git and Python 3.11 or newer. On a Mac, `uv` installs the right Python for this project only:

```bash
python3 -m pip install --user uv
python3 -m uv venv --seed --python 3.13 .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_preprocessing    # downloads the laws
streamlit run src/ui.py             # web interface, downloads the search model once (about 120 MB)
```

If Streamlit asks for an e-mail address the first time, press Return.

API: `uvicorn src.api:app --port 8000`, then open http://localhost:8000/docs.

```bash
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
     -d '{"question": "Can I hold my phone at a red light?"}'
curl 'localhost:8000/speeding?over=33'
```

**Newest law:** the data is fixed at 13 December 2026 so that results can be repeated.
`python -m src.data_preprocessing --latest` loads the current texts. The amounts are then up to date, but the
explanations in `topics.json` must be checked by a person if a rule itself has changed.

**With an LLM:** copy `.env.example` to `.env` and enter an Ollama, OpenAI or other compatible server.

## Results

`python eval/run_eval.py` repeats the benchmark. One half of the questions was used to choose the search method. These are
the results for the other half and for other languages, which were not looked at before:

| Right topic found | Keyword | Vector | Combined (used) |
|---|---|---|---|
| 44 English and German questions: first place | 86% | 89% | **91%** |
| 44 English and German questions: top 3 | 95% | 95% | **98%** |
| 16 questions in other languages: first place | 6% | 75% | **88%** |
| 16 questions in other languages: top 3 | 12% | 88% | **100%** |

- 11 of 12 speeding questions were understood correctly. The missed one gets general information instead of the exact fine.
- **Weak point:** only 14 of 20 questions on other subjects were rejected. "What is the speed of light?" gets an
  answer about speed limits. After this test I added a rule for questions about other countries, so the current
  code rejects 15.
- An answer took about 8 ms on the two-core test machine, without an LLM.

`python -m pytest` runs 34 tests. They compare fines with amounts read in the official catalogue.

## Fine-tuning (optional)

`src/fine_tuning.py` builds 264 training examples from the tables and topics, and trains a LoRA adapter for a small open model.
The goal is the style of the answer, not knowledge of the fines, because those can change.

```bash
python -m src.fine_tuning dataset
pip install -r requirements-finetune.txt
python -m src.fine_tuning train --model Qwen/Qwen2.5-0.5B-Instruct
```

The script has been run from start to finish only with a tiny untrained model, to check that it works. No real model has been
trained with it yet, so there is no quality result.

## Limits

- This is general information, not legal advice. Only the German text is binding.
- The explanations were written with AI help from the legal texts. No lawyer has checked them.
- The test questions were written for this project, also with AI help. Real users will ask in other ways.
- The quality of LLM answers has not been measured. The number check finds invented numbers, but not a correct number in
  the wrong place or a wrong sentence without numbers.
- Not included: fines for overloaded vehicles, some special rows for trucks, and rules of single cities.

## Data and licences

Law texts: [gesetze-im-internet.de](https://www.gesetze-im-internet.de) through the archive
[QuantLaw/gesetze-im-internet](https://github.com/QuantLaw/gesetze-im-internet). German laws are not protected by copyright
(UrhG, section 5). They are downloaded and are not part of this repository. Search model:
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), MIT, in the ONNX version by
[Xenova](https://huggingface.co/Xenova/multilingual-e5-small).

This project was built with the help of an AI assistant.
