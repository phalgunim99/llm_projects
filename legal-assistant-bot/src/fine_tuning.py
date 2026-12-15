"""Optional: train a small open LLM to answer in the style of this project, from the sources only.

    python -m src.fine_tuning dataset          # writes data/train.jsonl and data/valid.jsonl
    pip install -r requirements-finetune.txt
    python -m src.fine_tuning train --model Qwen/Qwen2.5-0.5B-Instruct

The goal is the form of the answer (short, plain, correct section, no invented numbers), not
knowledge: fines change, so the numbers must always come from the sources in the question.
"""
import argparse
import json
import random

from . import config
from .calculators import VEHICLES, penalty
from .inference import SYSTEM, get_assistant

PLACES = {"in": "in a built-up area", "out": "outside built-up areas"}
NOT_IN_SOURCES = "The sources don't answer this question."


def build_dataset(assistant, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Examples made from the official tables and the explanations. Whole topics and speeds are kept
    for validation, so that validation questions are really new."""
    rng = random.Random(seed)
    examples = []  # (group, question, sources, answer)

    # 1. Explanations: the right topic stands between two others, in random order.
    for topic in assistant.topics:
        for question in topic["ask"]:
            others = rng.sample([t for t in assistant.topics if t["id"] != topic["id"]], 2)
            sources = [topic, *others]
            rng.shuffle(sources)
            law = ", ".join(f"[{s}]" for s in topic["sources"][:2])
            examples.append((topic["id"], question, "\n\n".join(f"{t['title']} [{', '.join(t['sources'])}]\n{t['text']}" for t in sources),
                             f"{topic['text']}\n\n{law}"))
        # 2. The same question without the right source: the model must say so.
        examples.append((topic["id"], topic["ask"][0], "\n\n".join(f"{t['title']}\n{t['text']}" for t in others), NOT_IN_SOURCES))

    # 3. Speeding: read the right row of a table.
    for vehicle, label in VEHICLES.items():
        rows = [r for r in assistant.law["speeding"] if r["vehicle"] == vehicle]
        table = "\n".join(f"{r['from']} to {r['to'] or 'more'} km/h over: {PLACES['in']} {penalty(r['in'])}; {PLACES['out']} {penalty(r['out'])}"
                          for r in rows)
        for over in range(5, 76, 5):
            row = next(r for r in rows if r["from"] <= over and (r["to"] is None or over <= r["to"]))
            for place, words in PLACES.items():
                examples.append((f"speed-{over}", f"I drove {over} km/h too fast {words} ({label}). What is the fine?",
                                 f"Speeding, {label} [BKatV]\n{table}", f"The standard fine is {penalty(row[place])}. [BKatV]"))

    groups = sorted({g for g, *_ in examples})
    held_out = set(rng.sample(groups, len(groups) // 10))
    parts = [], []
    for group, question, sources, answer in examples:
        parts[group in held_out].append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Question:\n{question}\n\nSources:\n{sources}"},
            {"role": "assistant", "content": answer}]})
    for part in parts:
        rng.shuffle(part)
    return parts


def encode(tokenizer, messages: list[dict]) -> dict:
    """Only the answer counts for the loss. The question part gets the label -100 (ignored)."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("The chat template of this model is not supported")
    question, answer = (tokenizer(text, add_special_tokens=False)["input_ids"] for text in (prompt, full[len(prompt):]))
    return {"input_ids": question + answer, "labels": [-100] * len(question) + answer}


def train(model_name: str, output: str, epochs: float, max_length: int, batch: int) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    half = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16 if half else torch.float32)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()
    data = {}
    for part in ("train", "valid"):
        rows = [json.loads(line) for line in (config.DATA / f"{part}.jsonl").read_text().splitlines()]
        encoded = [encode(tokenizer, r["messages"]) for r in rows]
        # Never cut an example: the model would learn to stop in the middle of an answer.
        data[part] = [e for e in encoded if len(e["input_ids"]) <= max_length]
        print(f"{part}: {len(data[part])} examples, {len(rows) - len(data[part])} left out because they are too long")

    trainer = Trainer(
        model=model, train_dataset=data["train"], eval_dataset=data["valid"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
        args=TrainingArguments(output_dir=output, num_train_epochs=epochs, learning_rate=2e-4, per_device_train_batch_size=batch,
                               per_device_eval_batch_size=batch, logging_steps=10, eval_strategy="epoch", save_strategy="no",
                               bf16=half, report_to="none", seed=7))
    before = trainer.evaluate()["eval_loss"]
    trainer.train()
    after = trainer.evaluate()["eval_loss"]
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(f"Validation loss: {before:.3f} before, {after:.3f} after. The adapter is in {output}")
    return {"before": before, "after": after}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("dataset")
    t = commands.add_parser("train")
    t.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    t.add_argument("--output", default=str(config.DATA / "adapter"))
    t.add_argument("--epochs", type=float, default=3)
    t.add_argument("--max-length", type=int, default=2048)
    t.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    if args.command == "dataset":
        for name, part in zip(("train", "valid"), build_dataset(get_assistant())):
            (config.DATA / f"{name}.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in part))
            print(f"data/{name}.jsonl: {len(part)} examples")
    else:
        if not (config.DATA / "train.jsonl").exists():
            raise SystemExit("Run `python -m src.fine_tuning dataset` first.")
        train(args.model, args.output, args.epochs, args.max_length, args.batch)


if __name__ == "__main__":
    main()
