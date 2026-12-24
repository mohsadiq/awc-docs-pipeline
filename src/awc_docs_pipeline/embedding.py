from collections.abc import Callable

import ollama
import openai

Embed = Callable[[list[str]], list[list[float]]]


def ollama_embedder(model: str, base_url: str = "http://localhost:11434") -> Embed:
    client = ollama.Client(host=base_url)

    def embed(texts: list[str]) -> list[list[float]]:
        return [list(vector) for vector in client.embed(model=model, input=texts).embeddings]

    return embed


def openai_embedder(model: str, api_key: str) -> Embed:
    if not api_key:
        raise ValueError("EMBEDDING_PROVIDER is openai, but OPENAI_API_KEY is empty.")
    client = openai.OpenAI(api_key=api_key)

    def embed(texts: list[str]) -> list[list[float]]:
        response = client.embeddings.create(model=model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    return embed
