"""Measure whether search on an index still finds the right documents."""

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb

from awc_docs_pipeline.embedding import Embed
from awc_docs_pipeline.index import COLLECTION

TOP_K = 5


@dataclass(frozen=True)
class Question:
    text: str
    expected: list[str]  # finding any one of these doc_ids is a hit


@dataclass(frozen=True)
class Miss:
    question: Question
    found: list[str]


@dataclass(frozen=True)
class RetrievalResult:
    total: int
    misses: list[Miss]

    @property
    def hit_rate(self) -> float:
        return (self.total - len(self.misses)) / self.total


def load_questions(path: Path) -> list[Question]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            question = Question(row["question"], row["expected"])
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(f"{path}, line {number}: not a valid question") from error
        if not question.text or not isinstance(question.expected, list) or not question.expected:
            raise ValueError(f"{path}, line {number}: needs a question and a list of doc_ids")
        questions.append(question)
    if not questions:
        raise ValueError(f"{path}: no questions found")
    return questions


def check_retrieval(index_dir: Path, questions: list[Question], embed: Embed) -> RetrievalResult:
    with chromadb.PersistentClient(path=str(index_dir)) as client:
        collection = client.get_collection(COLLECTION, embedding_function=None)
        results = collection.query(
            query_embeddings=embed([q.text for q in questions]),
            n_results=TOP_K,
            include=["metadatas"],
        )

    misses = []
    for question, metadatas in zip(questions, results["metadatas"], strict=True):
        found = [str(m["doc_id"]) for m in metadatas]
        if not set(found) & set(question.expected):
            misses.append(Miss(question, found))
    return RetrievalResult(len(questions), misses)
