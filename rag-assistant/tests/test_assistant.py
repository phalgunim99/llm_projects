"""Answers, including what happens when the LLM gets things wrong.

The LLM is a small fake server that returns a prepared answer over real HTTP.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from src import api, config, rag_pipeline
from src.rag_pipeline import answer_with_rag, commands_in

CRASH = "Pod is crash looping. Container is in waiting state (reason: CrashLoopBackOff)."


@pytest.fixture
def fake_llm(monkeypatch):
    reply, received = {"status": 200, "text": ""}, []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": reply["text"]}}]}).encode()
            self.send_response(reply["status"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield reply, received
    server.shutdown()


def test_finds_and_quotes_the_runbook(retriever):
    r = answer_with_rag(CRASH, retriever)
    assert r["sources"][0]["title"] == "KubePodCrashLooping"
    assert "kubectl -n $NAMESPACE logs $POD" in r["answer"]
    assert len(r["sources"]) == 3 and all(s["text"] for s in r["sources"])


def test_alert_name_wins_over_search(retriever):
    r = answer_with_rag("KubeAPIDown: the disk is full", retriever)
    assert r["match"] == "exact" and r["sources"][0]["title"] == "KubeAPIDown"


def test_says_so_when_nothing_fits(retriever):
    r = answer_with_rag("How do I bake sourdough bread?", retriever)
    assert r["match"] == "none" and r["sources"] == []


def test_own_documents_are_found(retriever):
    assert answer_with_rag("the nightly backup did not finish", retriever)["sources"][0]["source"] == "sample.txt"


def test_empty_question(retriever):
    with pytest.raises(ValueError):
        answer_with_rag("  ", retriever)


def test_good_llm_answer_is_used(retriever, fake_llm):
    reply, received = fake_llm
    reply["text"] = "The app keeps dying [1]. Check `kubectl -n $NAMESPACE describe pod $POD` [1]."
    r = answer_with_rag(CRASH, retriever)
    assert r["answer"] == reply["text"] and r["written_by"] == config.LLM_MODEL and not r["warnings"]
    assert "KubePodCrashLooping" in received[0]["messages"][1]["content"]


@pytest.mark.parametrize("text, complaint", [
    ("Delete it: `kubectl delete pod $POD --force` [1]", "not in the documents"),
    ("Run this [1]\n```bash\nrm -rf /var/lib/data\n```", "not in the documents"),
    ("Just restart everything.", "No source is cited"),
    ("The app keeps dying [7].", "does not exist"),
])
def test_bad_llm_answers_are_replaced_by_the_runbook(retriever, fake_llm, text, complaint):
    reply, _ = fake_llm
    reply["text"] = text
    r = answer_with_rag(CRASH, retriever)
    assert r["written_by"] == "documents" and complaint in r["warnings"][0]
    assert "rm -rf" not in r["answer"] and "--force" not in r["answer"]


def test_llm_failure_is_survived(retriever, fake_llm):
    reply, _ = fake_llm
    reply["status"] = 500
    r = answer_with_rag(CRASH, retriever)
    assert r["written_by"] == "documents" and "could not be reached" in r["warnings"][0]


def test_command_detection():
    assert commands_in("Use `kubectl get pods` or `$ sudo df -h`, not `README.md`.") == ["kubectl get pods", "df -h"]


def test_api(retriever, monkeypatch):
    monkeypatch.setattr(rag_pipeline, "get_retriever", lambda: retriever)
    client = TestClient(api.app)
    assert client.post("/query", json={"question": CRASH}).json()["sources"][0]["title"] == "KubePodCrashLooping"
    assert client.post("/query", json={"question": ""}).status_code == 422
    message = {"receiver": "x", "alerts": [
        {"status": "firing", "labels": {"alertname": "KubeJobFailed"}, "annotations": {"description": "Job failed"}},
        {"status": "resolved", "labels": {"alertname": "KubeAPIDown"}, "annotations": {}}]}
    answers = client.post("/alertmanager", json=message).json()
    assert [(a["alert"], a["sources"][0]["title"]) for a in answers] == [("KubeJobFailed", "KubeJobFailed")]
