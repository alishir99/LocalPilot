import requests
import numpy as np

def embed(text):
    """Return the bge-m3 embedding of `text` (1024 numbers) from the local Ollama server."""
    response = requests.post(
        "http://127.0.0.1:11434/api/embed",
        json={"model": "bge-m3", "input": text},
    )
    vector = response.json()["embeddings"][0]
    return vector

def cosine(a,b):
    """Cosine similarity between two vectors: 1.0 = same direction, 0.0 = unrelated, -1.0 = opposite.

        cosine(a, b) = (a · b) / (|a| * |b|)

        a · b = sum(a[i] * b[i])        dot product
        |a|   = sqrt(sum(a[i] ** 2))    length of a

    Used to compare the meaning of two embeddings. Only direction matters, not length,
    so [1, 2] and [2, 4] give 1.0.
    """
    a,b = np.array(a), np.array(b)
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))


if __name__ == "__main__": 
    q  = embed("Hur många semesterdagar har jag?")
    s1 = embed("Anställda har 25 dagars ledighet per år.")
    s2 = embed("Kontoret ligger på Lindholmen i Göteborg.")

    print("q vs s1:", cosine(q, s1))
    print("q vs s2:", cosine(q, s2))
    print(cosine([1, 0, 0], [0.9, 0.1, 0]))