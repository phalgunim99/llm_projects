from fastapi import FastAPI
from pydantic import BaseModel
from .rag_pipeline import answer_with_rag

app = FastAPI(title='RAG Assistant')

class Query(BaseModel):
    question: str

@app.post('/query')
async def query(q: Query):
    return answer_with_rag(q.question)
