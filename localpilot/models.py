import requests

from localpilot import config


def embed_many(texts):
    """Return one embedding (a list of numbers) per text. Sends them to Ollama in batches."""
    vectors = []
    for i in range(0, len(texts), config.EMBED_BATCH_SIZE):
        response = requests.post(
            f"{config.OLLAMA_URL}/api/embed",
            json={"model": config.EMBED_MODEL, "input": texts[i:i + config.EMBED_BATCH_SIZE]},
            timeout=300,
        )
        response.raise_for_status()
        vectors += response.json()["embeddings"]
    return vectors


def embed(text):
    """Return the embedding for a single text."""
    return embed_many([text])[0]


def chat(messages, schema=None, model=None, temperature=0):
    """Send a chat (a list of {"role", "content"} messages) to the local LLM and return its reply.
    With `schema` (a JSON schema), the reply is forced to be JSON matching it.
    `model` overrides CHAT_MODEL, so each agent can use its own model."""
    body = {
        "model": model or config.CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature},
    }
    if schema:
        body["format"] = schema
    response = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=300)
    response.raise_for_status()
    return response.json()["message"]["content"]