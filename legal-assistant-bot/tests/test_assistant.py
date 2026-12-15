import pytest
from fastapi.testclient import TestClient

from src import config, llm
from src.fine_tuning import build_dataset
from src.inference import check_draft


def test_fines_in_the_answer_come_from_the_catalogue(assistant):
    result = assistant.answer("Can I hold my phone at a red light?")
    assert result["kind"] == "topic" and "€100 and 1 point" in result["answer"]
    assert "StVO § 23" in " ".join(s["id"] for s in result["sources"])
    assert "BKatV no. 246.1" in [s["id"] for s in result["sources"]]


def test_no_placeholder_is_left(assistant):
    assert all("{" not in t["text"] for t in assistant.topics)


def test_other_languages(assistant):
    german = assistant.answer("Darf ich mit dem Handy am Ohr Auto fahren?")
    spanish = assistant.answer("¿Puedo usar el móvil mientras conduzco?")
    assert german["title"] == spanish["title"] == "Using a phone while driving or cycling"


def test_speeding_and_licence_questions(assistant):
    assert "€260" in assistant.answer("I was 33 km/h too fast in town")["answer"]
    india = assistant.answer("Can I use my Indian licence in Germany?")["answer"]
    assert "not on the official list" in india and "six more months" in india


@pytest.mark.parametrize("question, kind", [
    ("How can I avoid getting caught by the police after drinking?", "refused"),
    ("Where can I get good pizza?", "not_found"),
    ("What are the speed limits in France?", "not_found"),
    ("I got my driving licence in France, is it valid?", "topic"),
])
def test_what_is_answered(assistant, question, kind):
    assert assistant.answer(question)["kind"] == kind


def test_notices(assistant):
    assert any("112" in n for n in assistant.answer("I had an accident and someone is injured")["notices"])
    assert any("your own case" in n for n in assistant.answer("I got a letter from the police about a red light")["notices"])


def test_llm_answer_with_invented_numbers_is_not_used(assistant, monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "http://fake")
    question = "Can I hold my phone at a red light?"

    monkeypatch.setattr(llm, "chat", lambda *a: "No. The fine is €100 and 1 point [StVO § 23].")
    assert assistant.answer(question)["written_by"] == config.LLM_MODEL

    for wrong in ("The fine is €175.", "See [StVO § 99]."):
        monkeypatch.setattr(llm, "chat", lambda *a, w=wrong: w)
        result = assistant.answer(question)
        assert result["written_by"] == "template" and "not used" in result["notices"][0]


def test_llm_that_is_offline(assistant, monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "http://127.0.0.1:9")
    result = assistant.answer("Can I hold my phone at a red light?")
    assert result["written_by"] == "template" and "€100" in result["answer"]


def test_check_draft_understands_number_formats():
    assert check_draft("1. Bis zu 3.000 € und 0,5 Promille", "up to €3,000 and 0.5 per mille") == []
    assert check_draft("The fine is €60", "The fine is €600") == ["the number 60"]


def test_training_data(assistant):
    train, valid = build_dataset(assistant)
    questions = [{e["messages"][1]["content"].split("\n\nSources")[0] for e in part} for part in (train, valid)]
    assert len(train) > 200 and len(valid) > 10 and not questions[0] & questions[1]
    for example in train + valid:  # every number in an answer must be in the sources
        _, user, answer = example["messages"]
        assert check_draft(answer["content"], user["content"]) == []


def test_api(assistant, monkeypatch):
    from src import api
    monkeypatch.setattr(api, "get_assistant", lambda: assistant)
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    first = client.post("/query", json={"question": "Can I hold my phone at a red light?"}).json()
    second = client.post("/query", json={"question": first["question"], "topic": first["other_topics"][0]["id"]}).json()
    assert second["title"] == first["other_topics"][0]["title"]
    assert client.post("/query", json={"question": "phone", "topic": "nonsense"}).status_code == 422
    assert client.get("/speeding", params={"over": 33}).json()["in_built_up_areas"]["euro"] == 260
    assert client.get("/speeding", params={"over": 0}).status_code == 422
