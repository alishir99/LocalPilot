import requests

response = requests.post(
    "http://localhost:11434/api/embed",
    json={"model": "bge-m3", "input": "Hur många semesterdagar har jag?"},
)
vector = response.json()["embeddings"][0]

print(len(vector))
print(vector[:5])