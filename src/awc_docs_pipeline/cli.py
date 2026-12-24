import argparse
import sqlite3
import sys
import time
from datetime import UTC, datetime

import chromadb.errors
import ollama
import openai

from awc_docs_pipeline.config import Config
from awc_docs_pipeline.embedding import Embed, ollama_embedder, openai_embedder
from awc_docs_pipeline.index import DamagedIndexError
from awc_docs_pipeline.manifest import IndexSettings
from awc_docs_pipeline.report import report_failure, report_result, to_markdown, write_report
from awc_docs_pipeline.run import Outcome, run_pipeline

EXIT_ERROR = 1
EXIT_REJECTED = 3  # argparse already uses 2

EXPECTED_ERRORS = (
    OSError,  # includes ConnectionError, when Ollama isn't running
    ValueError,
    ollama.ResponseError,
    openai.OpenAIError,
    sqlite3.Error,
    chromadb.errors.ChromaError,
    DamagedIndexError,
)


def _embedder(config: Config) -> Embed:
    if config.embedding_provider == "openai":
        return openai_embedder(config.embedding_model, config.openai_api_key.get_secret_value())
    return ollama_embedder(config.embedding_model, config.ollama_base_url)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="awc-docs-pipeline",
        description="Update the search index from the data folder. Settings: see .env.example.",
        epilog="Exit codes: 0 success, 1 error, 3 rejected by the retrieval check.",
    )
    parser.parse_args(argv)

    try:
        config = Config()
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_ERROR

    started_at = datetime.now(UTC)
    start = time.perf_counter()
    try:
        result = run_pipeline(
            data_dir=config.data_dir,
            index_dir=config.chroma_dir,
            settings=IndexSettings(embedding_model=config.embedding_model),
            embed=_embedder(config),
            questions_file=config.questions_file,
            min_hit_rate=config.min_hit_rate,
        )
    except EXPECTED_ERRORS as error:
        message = f"{type(error).__name__}: {error}"
        print(f"Error: {message}", file=sys.stderr)
        report = report_failure(message, started_at, time.perf_counter() - start)
        exit_code = EXIT_ERROR
    else:
        duration = time.perf_counter() - start
        report = report_result(result, started_at, duration, config.min_hit_rate)
        exit_code = EXIT_REJECTED if result.outcome is Outcome.REJECTED else 0

    print(to_markdown(report))
    try:
        print(f"Report: {write_report(report, config.reports_dir, started_at)}")
    except OSError as error:
        print(f"Error: could not write the report: {error}", file=sys.stderr)
        return exit_code or EXIT_ERROR
    return exit_code
