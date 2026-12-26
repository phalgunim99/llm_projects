# LLM projects

Assistants that answer from real documents, and agent projects that measure how LLM agents use tools, resist attacks
and remember. Everything runs on a normal laptop without an API key.

| Project | Question it answers | Data |
|---|---|---|
| [rag-assistant](rag-assistant) | An alert fired. Which runbook explains it, and what do I do first? | 108 Kubernetes runbooks, 143 alert rules |
| [legal-assistant-bot](legal-assistant-bot) | What are the traffic rules in Germany, and what does a mistake cost? | Five German laws, 555 official fines |
| [mcp-agent-eval](mcp-agent-eval) | How well does an LLM agent use MCP tools, and where does it fail? | 62 graded tasks on the runbook tools |
| [mcp-poisoning-eval](mcp-poisoning-eval) | How often do malicious MCP servers hijack an agent, and which client defences work? | 4 attacks x 4 defences |
| [agent-memory-eval](agent-memory-eval) | With the same context budget, what should a long-running agent remember? | AMA-Bench, 2,496 questions |

Start with the README in each folder. Each project has its own Python environment.
