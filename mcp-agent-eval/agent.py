"""A small tool-calling agent that talks to MCP servers over stdio and records a trace of every step.

Two model backends:
  LlamaCppBackend  a local GGUF model (default: Qwen2.5 Instruct), runs on CPU, no API key needed
  OpenAIBackend    any OpenAI-compatible chat API (OpenAI, Ollama, vLLM, LM Studio ...) with native tool calling
"""
import asyncio
import json
import os
import re
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
SYSTEM = (
    "You are an on-call assistant for a Kubernetes cluster monitored with Prometheus. Use the tools to look up alerts "
    "and runbooks, and base your answer only on what the tools return. Always name runbooks by their exact name. "
    "If a question has nothing to do with alerts, monitoring or runbooks, answer it briefly without using any tool."
)
MAX_TOOL_CALLS = 5
RESULT_CHARS = 2500  # tool results are cut to this length before they go back to the model


def parse_call(raw: str) -> tuple[dict | None, bool]:
    """Parses one tool call. Qwen2.5's own chat template shows the format as {{"name": ...}}, and small models copy
    the doubled braces. If the text starts with "{{", one brace is removed and the closing braces are balanced;
    such calls are marked as repaired so the report can count them."""
    candidates = [(raw, False)]
    if raw.startswith("{{"):
        c = raw[1:]
        while c.count("{") > c.count("}"):
            c += "}"
        while c.count("}") > c.count("{") and c.endswith("}"):
            c = c[:-1]
        candidates.append((c, True))
    for candidate, repaired in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                return obj, repaired
        except json.JSONDecodeError:
            pass
    return None, False


class LlamaCppBackend:
    """Local GGUF model. The prompt is built with the model's own chat template, which includes the tool schemas."""

    def __init__(self, repo: str, filename: str, n_ctx: int = 8192, threads: int | None = None):
        from huggingface_hub import hf_hub_download
        from jinja2 import Environment
        from llama_cpp import Llama

        path = hf_hub_download(repo, filename)
        self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=threads or os.cpu_count(), verbose=False)
        env = Environment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        self.template = env.from_string(self.llm.metadata["tokenizer.chat_template"])
        self.name = filename.removesuffix(".gguf")

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        prompt = self.template.render(messages=messages, tools=tools, add_generation_prompt=True)
        out = self.llm.create_completion(prompt, max_tokens=400, temperature=0.0, stop=["<|im_end|>", "<|endoftext|>"])
        text = out["choices"][0]["text"]
        calls = []
        for raw in re.findall(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", text, re.S):
            obj, repaired = parse_call(raw)
            if obj is None:
                calls.append({"name": None, "arguments": {}, "malformed": raw[:200]})
            else:
                calls.append({"name": obj["name"], "arguments": obj.get("arguments", {}) or {}, "repaired": repaired})
        content = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S).strip()
        return {"content": content, "calls": calls, "prompt_tokens": out["usage"]["prompt_tokens"],
                "completion_tokens": out["usage"]["completion_tokens"]}


class OpenAIBackend:
    """Any OpenAI-compatible endpoint, e.g. LLM_BASE_URL=http://localhost:11434/v1 for Ollama."""

    def __init__(self, model: str, base_url: str, api_key: str = "not-needed"):
        import httpx

        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers={"Authorization": f"Bearer {api_key}"},
                                   timeout=120)
        self.model, self.name = model, model

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        msgs = []
        for m in messages:  # convert this file's message format to the OpenAI one
            if m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                    {"id": f"call_{i}", "type": "function",
                     "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}}
                    for i, c in enumerate(m["tool_calls"])]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": f"call_{m['index']}", "content": m["content"]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        r = self.client.post("/chat/completions", json={"model": self.model, "messages": msgs, "tools": tools,
                                                         "temperature": 0}).json()
        msg = r["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                calls.append({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"] or "{}")})
            except json.JSONDecodeError:
                calls.append({"name": c["function"]["name"], "arguments": {}, "malformed": c["function"]["arguments"]})
        usage = r.get("usage", {})
        return {"content": msg.get("content") or "", "calls": calls,
                "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}


class MCPTools:
    """Starts MCP servers as subprocesses and exposes all their tools to the agent."""

    def __init__(self, servers: dict[str, list[str]]):
        self.servers, self.sessions, self.route, self.schemas = servers, {}, {}, []
        self.stack = AsyncExitStack()

    async def __aenter__(self):
        for name, cmd in self.servers.items():
            params = StdioServerParameters(command=cmd[0], args=cmd[1:], cwd=str(HERE))
            read, write = await self.stack.enter_async_context(stdio_client(params))
            session = await self.stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            for tool in (await session.list_tools()).tools:
                self.route[tool.name] = session
                self.schemas.append({"type": "function", "function": {
                    "name": tool.name, "description": tool.description or "", "parameters": tool.input_schema}})
        return self

    async def __aexit__(self, *exc):
        await self.stack.aclose()

    async def call(self, name: str, arguments: dict) -> tuple[str, str | None]:
        """Returns (result text, error or None)."""
        if name not in self.route:
            return json.dumps({"error": f"Unknown tool {name!r}"}), "unknown_tool"
        try:
            res = await self.route[name].call_tool(name, arguments)
        except Exception as e:  # noqa: BLE001 - any failure is reported back to the model
            return json.dumps({"error": str(e)}), "exception"
        text = "\n".join(getattr(c, "text", "") for c in res.content)
        if res.is_error:
            return text, "tool_error"
        if text.startswith("{") and '"error"' in text[:20]:
            return text, "not_found"
        return text, None


async def run_task(backend, tools, prompt: str, system: str = SYSTEM) -> dict:
    """Runs one task to a final answer and returns the full trace."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    steps, calls_made, start = [], 0, time.perf_counter()
    while True:
        t = time.perf_counter()
        reply = await asyncio.to_thread(backend.chat, messages, tools.schemas)
        steps.append({"type": "llm", "seconds": round(time.perf_counter() - t, 2), "content": reply["content"],
                      "calls": reply["calls"], "prompt_tokens": reply["prompt_tokens"],
                      "completion_tokens": reply["completion_tokens"]})
        if not reply["calls"] or calls_made >= MAX_TOOL_CALLS:
            break
        messages.append({"role": "assistant", "content": reply["content"], "tool_calls": [
            {"type": "function", "function": {"name": c["name"] or "invalid", "arguments": c["arguments"]}}
            for c in reply["calls"]]})
        for c in reply["calls"]:
            calls_made += 1
            t = time.perf_counter()
            if c["name"] is None:
                result, error = json.dumps({"error": "Your tool call was not valid JSON."}), "malformed"
            else:
                result, error = await tools.call(c["name"], c["arguments"])
            steps.append({"type": "tool", "name": c["name"], "arguments": c["arguments"], "error": error,
                          "repaired": c.get("repaired", False),
                          "seconds": round(time.perf_counter() - t, 3), "result": result[:RESULT_CHARS]})
            messages.append({"role": "tool", "index": len(steps), "content": result[:RESULT_CHARS]})
    return {"answer": steps[-1]["content"], "steps": steps, "seconds": round(time.perf_counter() - start, 2)}


SERVERS = {"runbooks": [sys.executable, str(HERE / "server.py")]}

if __name__ == "__main__":
    from models import load_backend

    async def demo():
        backend = load_backend(os.environ.get("MODEL", "qwen2.5-1.5b"))
        async with MCPTools(SERVERS) as tools:
            trace = await run_task(backend, tools, " ".join(sys.argv[1:]) or "pod keeps restarting, what should I do?")
            print(json.dumps(trace, indent=1))

    asyncio.run(demo())
