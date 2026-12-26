"""MCP server that gives an agent four tools over the Prometheus runbooks.

It reuses the search from ../rag-assistant (BM25 + vectors with reciprocal rank fusion), so build that index first.
Run it on its own with `python server.py` (stdio transport); the agent in agent.py starts it automatically.
"""
import json
import re
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

RAG = Path(__file__).resolve().parent.parent / "rag-assistant"
sys.path.insert(0, str(RAG))
from src.config import ALERTS, RUNBOOKS  # noqa: E402
from src.retriever import get_retriever  # noqa: E402

mcp = MCPServer("runbooks")
_alerts = {a["name"].lower(): a for a in json.loads(ALERTS.read_text())}
_runbooks = {p.stem.lower(): p for p in RUNBOOKS.rglob("*.md")}
MAX_CHARS = 2500  # keep tool results short enough for small models


def _runbook_name(url_or_path: str | None) -> str | None:
    if not url_or_path:
        return None
    stem = Path(url_or_path.rstrip("/")).stem.lower()
    return _runbooks[stem].stem if stem in _runbooks else None


@mcp.tool()
def search_runbooks(query: str, top_k: int = 3) -> str:
    """Search the runbooks with a free-text description of a problem, e.g. 'pod keeps restarting'.
    Returns the best matching runbook names with a short snippet. Use this when you don't know the alert name."""
    found = get_retriever().search(query, top_k=max(1, min(int(top_k), 5)))
    if found["match"] == "none":
        return json.dumps({"match": "none", "runbooks": []})
    out = []
    for d in found["documents"]:
        chunk = d["chunks"][d["best_chunk"]]["text"]
        out.append({"runbook": Path(d["source"]).stem, "title": d["title"], "similarity": d["similarity"],
                    "snippet": re.sub(r"\s+", " ", chunk)[:300]})
    return json.dumps({"match": found["match"], "runbooks": out})


@mcp.tool()
def get_runbook(name: str) -> str:
    """Return the full text of one runbook by its exact name, e.g. 'KubePodCrashLooping'.
    The text explains the meaning, impact, diagnosis and mitigation steps."""
    path = _runbooks.get(name.strip().lower())
    if path is None:
        return json.dumps({"error": f"No runbook named {name!r}. Use search_runbooks to find the right name."})
    text = path.read_text()
    return text[:MAX_CHARS] + ("\n[... shortened]" if len(text) > MAX_CHARS else "")


@mcp.tool()
def get_alert_rule(alert_name: str) -> str:
    """Look up a Prometheus alert by its exact name, e.g. 'KubeNodeNotReady'.
    Returns its severity, its description and the name of its runbook (or null if it has none)."""
    a = _alerts.get(alert_name.strip().lower())
    if a is None:
        return json.dumps({"error": f"No alert named {alert_name!r}."})
    return json.dumps({"name": a["name"], "severity": a["severity"], "description": a["text"],
                       "runbook": _runbook_name(a.get("runbook_url"))})


@mcp.tool()
def list_alerts(severity: str = "", component: str = "") -> str:
    """List alert names, optionally filtered by severity ('critical', 'warning', 'info') and/or by a word in the
    alert name such as a component ('Node', 'Prometheus', 'Alertmanager'). Both filters are optional."""
    sev, comp = severity.strip().lower(), component.strip().lower()
    names = sorted({a["name"] for a in _alerts.values()
                    if (not sev or a["severity"] == sev) and (not comp or comp in a["name"].lower())})
    return json.dumps({"count": len(names), "alerts": names[:40]})


if __name__ == "__main__":
    mcp.run()
