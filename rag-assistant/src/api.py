"""REST API: uvicorn src.api:app --port 8001   (docs at /docs)"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .rag_pipeline import answer_with_rag

app = FastAPI(title="On-call runbook assistant")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=4000, examples=["Pod is restarting 0.5 times / 10 minutes"])


class Alert(BaseModel):
    status: str = "firing"
    labels: dict[str, str] = {}
    annotations: dict[str, str] = {}


class AlertmanagerMessage(BaseModel):
    """The message that Prometheus Alertmanager sends to a webhook. Other fields are ignored."""
    alerts: list[Alert] = Field(max_length=100)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query")
def query(q: Query) -> dict:
    try:
        return answer_with_rag(q.question)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/alertmanager")
def alertmanager(message: AlertmanagerMessage) -> list[dict]:
    """Set this address as a webhook receiver in Alertmanager to get an answer for each firing alert."""
    answers = []
    for alert in message.alerts:
        text = " ".join(filter(None, (alert.labels.get("alertname"), alert.annotations.get("summary"),
                                      alert.annotations.get("description"))))[:4000]
        if alert.status == "firing" and text:
            answers.append({"alert": alert.labels.get("alertname"), **answer_with_rag(text)})
    return answers
