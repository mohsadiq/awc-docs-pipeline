"""Show the pipeline's behaviour in four runs, on a temporary copy of the data.

Run: uv run python scripts/demo.py
Needs Ollama with nomic-embed-text, or the OpenAI settings in .env.example.
Exits with an error if a run doesn't end as expected.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
COLUMNS = ("Run", "New", "Changed", "Skipped", "Deleted", "Quarantined")
COLUMNS += ("Chunks embedded", "Hit rate at 5", "Published")


class Demo:
    def __init__(self, folder: Path) -> None:
        self.docs = folder / "data" / "docs"
        self.questions = folder / "retrieval.jsonl"
        self.reports = folder / "reports"
        self.rows: list[tuple] = []
        self.details: list[str] = []
        self.problems: list[str] = []
        self.env = os.environ | {
            "DATA_DIR": str(folder / "data"),
            "CHROMA_DIR": str(folder / "index"),
            "REPORTS_DIR": str(self.reports),
            "QUESTIONS_FILE": str(self.questions),
        }
        shutil.copytree(ROOT / "data", folder / "data")
        shutil.copy(ROOT / "evals" / "retrieval.jsonl", self.questions)

    def run(self, name: str, exit_code: int, **expected: object) -> None:
        shutil.rmtree(self.reports, ignore_errors=True)
        process = subprocess.run(
            ["awc-docs-pipeline"], env=self.env, stdout=subprocess.DEVNULL, check=False
        )
        [json_file] = self.reports.glob("*.json")
        report = json.loads(json_file.read_text(encoding="utf-8"))

        actual = {key: report[key] for key in expected}
        if (process.returncode, actual) != (exit_code, expected):
            self.problems.append(
                f"{name}: expected exit code {exit_code} and {expected}, "
                f"got {process.returncode} and {actual}"
            )

        retrieval = report["retrieval"]
        self.rows.append(
            (
                name,
                report["new"],
                report["changed"],
                report["skipped"],
                report["deleted"],
                len(report["quarantined"]),
                report["chunks_embedded"],
                f"{retrieval['hits']}/{retrieval['questions']}" if retrieval else "not run",
                {"published": "yes", "unchanged": "no change"}.get(report["outcome"], "no"),
            )
        )
        markdown = json_file.with_suffix(".md").read_text(encoding="utf-8")
        self.details.append(f"<details><summary>Report: {name}</summary>\n\n{markdown}\n</details>")

    def summary(self) -> str:
        lines = [COLUMNS, ("---",) * len(COLUMNS), *self.rows]
        table = "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)
        problems = [f"**Unexpected result.** {p}" for p in self.problems]
        return "\n\n".join(["# Pipeline demo", *problems, table, *self.details]) + "\n"


def run_demo(demo: Demo) -> None:
    demo.run("First", 0, outcome="published")
    demo.run("Second, no changes", 0, outcome="unchanged", chunks_embedded=0)

    with (demo.docs / "customer-faq.md").open("a", encoding="utf-8") as faq:
        faq.write("\n## Electric bikes\n\n**Do you sell electric bikes?**\nNot yet.\n")
    (demo.docs / "shipping-and-delivery-policy.md").unlink()
    questions = demo.questions.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [q for q in questions if json.loads(q)["expected"] != ["POL-004"]]
    demo.questions.write_text("".join(kept), encoding="utf-8")
    demo.run("One edit, one delete", 0, outcome="published", changed=1, deleted=1)

    (demo.docs / "warranty-policy.md").unlink()
    demo.run("Policy deleted, questions not updated", 3, outcome="rejected", deleted=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, help="also append the result to this file")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        demo = Demo(Path(folder))
        run_demo(demo)

    summary = demo.summary()
    print(summary)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as file:
            file.write(summary)
    return 1 if demo.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
