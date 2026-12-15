"""Small client for any server that speaks the OpenAI chat API (Ollama, OpenAI, vLLM, ...)."""
import re

import httpx

from . import config


class LLMError(RuntimeError):
    pass


def available() -> bool:
    return bool(config.LLM_BASE_URL)


def chat(system: str, user: str) -> str:
    try:
        r = httpx.post(
            f"{config.LLM_BASE_URL}/chat/completions", timeout=config.LLM_TIMEOUT,
            headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
            json={"model": config.LLM_MODEL, "temperature": 0,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
        raise LLMError(str(e)) from e
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise LLMError("empty answer")
    return text
