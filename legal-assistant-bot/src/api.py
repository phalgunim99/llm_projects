"""REST API: uvicorn src.api:app --port 8000   (docs at /docs)"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .calculators import penalty, speeding_fine
from .inference import get_assistant

app = FastAPI(title="German traffic rules assistant")


class Query(BaseModel):
    question: str = Field(min_length=2, max_length=1000, examples=["Can I hold my phone at a red light?"])
    topic: str | None = Field(None, description="Set this to one of 'other_topics' if the first match was wrong")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "law_version": get_assistant().law["version"]}


@app.post("/query")
def query(q: Query) -> dict:
    try:
        return get_assistant().answer(q.question, q.topic)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/speeding")
def speeding(over: int, vehicle: Literal["car", "heavy", "dangerous_goods_or_bus"] = "car") -> dict:
    """Fine, points and driving ban for driving `over` km/h faster than allowed."""
    if not 1 <= over <= 300:
        raise HTTPException(422, "over must be between 1 and 300")
    row = speeding_fine(get_assistant().law, over, vehicle)
    return {"in_built_up_areas": {**row["in"], "text": penalty(row["in"])},
            "outside_built_up_areas": {**row["out"], "text": penalty(row["out"])}, "catalogue_number": row["number"]}
