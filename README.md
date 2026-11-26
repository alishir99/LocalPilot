# LocalPilot

A private AI agent on your PC. Press a hotkey, ask in plain language, and it finds
your files, answers with sources, and acts after your approval. 100% local: nothing
leaves your computer.

`Python · LangGraph · MCP · PostgreSQL + pgvector · Ollama`

> Work in progress.

## Requirements

- [Python 3.11+](https://www.python.org/downloads/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (runs the database)
- [Ollama](https://ollama.com/download) (runs the AI models)

## Install

```bash
git clone https://github.com/alishir99/localpilot.git
cd localpilot

python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env            # Windows   (macOS/Linux: cp .env.example .env)
# then open .env and set DOCS_FOLDER to the folder LocalPilot may read

ollama pull bge-m3
ollama pull qwen3.5:4b

docker compose up -d              # starts the database
```

## Run

Coming soon.
