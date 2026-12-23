from collections.abc import Callable

import ollama

Embed = Callable[[list[str]], list[list[float]]]


def ollama_embedder(model: str, base_url: str = "http://localhost:11434") -> Embed:
    client = ollama.Client(host=base_url)

    def embed(texts: list[str]) -> list[list[float]]:
        return [list(vector) for vector in client.embed(model=model, input=texts).embeddings]

    return embed
