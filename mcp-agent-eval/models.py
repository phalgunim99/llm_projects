"""Models the evaluation can run. Local GGUF models download from Hugging Face on first use."""
import os

LOCAL = {
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    "qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
}


def load_backend(name: str):
    """A name from LOCAL, or 'api:<model>' for an OpenAI-compatible API (set LLM_BASE_URL and LLM_API_KEY)."""
    from agent import LlamaCppBackend, OpenAIBackend

    if name.startswith("api:"):
        return OpenAIBackend(name[4:], os.environ["LLM_BASE_URL"], os.environ.get("LLM_API_KEY", "not-needed"))
    repo, filename = LOCAL[name]
    return LlamaCppBackend(repo, filename)
