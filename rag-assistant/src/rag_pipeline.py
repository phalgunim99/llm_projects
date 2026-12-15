from .retriever import retrieve

def answer_with_rag(query: str):
    hits = retrieve(query, top_k=5)
    context = '\n---\n'.join([h['chunk'][:1000] for h in hits])
    # Here call your LLM (OpenAI / local) with prompt+context.
    # For now we return a stub combining context + query.
    return {'query': query, 'context': context, 'answer': 'This is a stub. Integrate your LLM here.'}
