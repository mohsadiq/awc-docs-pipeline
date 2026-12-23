"""Swap a staged index in as the live one."""

import shutil
from pathlib import Path


def previous_dir(index_dir: Path) -> Path:
    return index_dir.with_name(f"{index_dir.name}.previous")


def publish(staging: Path, index_dir: Path) -> None:
    previous = previous_dir(index_dir)
    if index_dir.exists():
        index_dir.rename(previous)
    try:
        staging.rename(index_dir)
    except OSError:
        if previous.exists():
            previous.rename(index_dir)
        raise
    # The new index is live, so a failed cleanup isn't a failed run. The next run tries again.
    shutil.rmtree(previous, ignore_errors=True)


def recover_interrupted_swap(index_dir: Path) -> bool:
    """Clean up after a run that died while publishing. Returns whether the old index came back."""
    previous = previous_dir(index_dir)
    if not previous.exists():
        return False
    if index_dir.exists():  # the new index was already in place
        shutil.rmtree(previous)
        return False
    previous.rename(index_dir)
    return True
