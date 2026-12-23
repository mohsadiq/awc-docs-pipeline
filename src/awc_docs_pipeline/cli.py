import argparse
import sys

import ollama

from awc_docs_pipeline.config import Config
from awc_docs_pipeline.embedding import ollama_embedder
from awc_docs_pipeline.manifest import IndexSettings
from awc_docs_pipeline.run import Outcome, RunResult, run_pipeline

EXIT_ERROR = 1
EXIT_REJECTED = 3  # argparse already uses 2


def _print_summary(result: RunResult, config: Config) -> None:
    if result.recovered:
        print("Restored the previous index after an interrupted publish.")
    if result.staged is None:
        print("Nothing changed.")
        return

    changes = result.staged.changes
    print(
        f"{len(changes.new)} new, {len(changes.changed)} changed, "
        f"{len(changes.unchanged)} unchanged, {len(changes.deleted)} deleted. "
        f"{result.staged.chunks_embedded} chunks embedded."
    )
    for file in result.staged.processed:
        if file.record.reason:
            print(f"  {file.record.status}: {file.record.path} ({file.record.reason})")

    if result.retrieval is None:
        print("Retrieval check skipped: no question file.")
    else:
        hits = result.retrieval.total - len(result.retrieval.misses)
        print(f"Hit rate at 5: {hits}/{result.retrieval.total} (minimum {config.min_hit_rate:.0%})")
        for miss in result.retrieval.misses:
            expected = " or ".join(miss.question.expected)
            print(f"  missed: {miss.question.text} (expected {expected})")

    if result.outcome is Outcome.PUBLISHED:
        print(f"Published to {config.chroma_dir}.")
    else:
        print("Not published: the live index is unchanged.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="awc-docs-pipeline",
        description="Update the search index from the data folder. Settings: see .env.example.",
        epilog="Exit codes: 0 success, 1 error, 3 rejected by the retrieval check.",
    )
    parser.parse_args(argv)

    try:
        config = Config()
        result = run_pipeline(
            data_dir=config.data_dir,
            index_dir=config.chroma_dir,
            settings=IndexSettings(embedding_model=config.embedding_model),
            embed=ollama_embedder(config.embedding_model, config.ollama_base_url),
            questions_file=config.questions_file,
            min_hit_rate=config.min_hit_rate,
        )
    except (OSError, ValueError, ollama.ResponseError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_ERROR

    _print_summary(result, config)
    return EXIT_REJECTED if result.outcome is Outcome.REJECTED else 0
