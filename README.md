# AWC Docs Pipeline

[![CI](https://github.com/mohsadiq/awc-docs-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/mohsadiq/awc-docs-pipeline/actions/workflows/ci.yml)

Keeps a document search index up to date. It embeds only the files that changed, sets bad files aside instead of crashing, and publishes a new index only if search still finds the right documents.

It builds the index for [awc-langgraph-agent](https://github.com/mohsadiq/awc-langgraph-agent), a customer-service agent for a fictional bike company. The agent only reads the index; its Docker setup runs this pipeline at every start.

Built with Chroma, Ollama, PyMuPDF and SQLite. Runs fully locally by default, or with OpenAI embeddings.

## Results

Four runs in a row on the sample documents: 8 Markdown files and 9 PDFs, 5 of them broken on purpose.

| Run | New | Changed | Skipped | Deleted | Quarantined | Chunks embedded | Hit rate at 5 | Published |
|---|---|---|---|---|---|---|---|---|
| First | 17 | 0 | 0 | 0 | 5 | 90 | 18/18 | yes |
| Second, no changes | 0 | 0 | 17 | 0 | 5 | **0** | not run | no change |
| One edit, one delete | 0 | 1 | 15 | 1 | 5 | 8 | 17/17 | yes |
| Policy deleted, questions not updated | 0 | 0 | 15 | 1 | 5 | 0 | 16/17 | **no** |

*Hit rate at 5* is how often an expected document is in the top 5 search results. *Quarantined* counts every bad file known so far, not just new ones. The third run also removes the deleted document's question, which is why it has 17.

Measured on an Apple M4 Pro with `nomic-embed-text`. The first run took 2.9 seconds and the second 0.01. To reproduce the table, run `uv run python scripts/demo.py`.

It replaced the agent's own ingest code after both were compared on the agent's documents. The 90 chunks had identical text, metadata and vectors, and the agent gave the same answer to all 20 document questions in its eval set, word for word.

### A bad file doesn't stop the run

Each bad file is listed with a reason in every report until it's fixed:

| File | Reason |
|---|---|
| pdfs/broken-corrupt.pdf | unreadable |
| pdfs/broken-duplicate-doc-id.pdf | duplicate_doc_id |
| pdfs/broken-encrypted.pdf | encrypted |
| pdfs/broken-missing-doc-id.pdf | missing_doc_id |
| pdfs/broken-no-text.pdf | no_text |

There is also `garbled_text`, for PDFs whose text comes out as unreadable characters. If an edit breaks a file that used to work, its last good version stays searchable and the report lists it as stale.

### A worse index isn't published

In the fourth run, the warranty policy was deleted but a question still depends on it. The run exits with code 3, leaves the live index alone and reports what was missed:

| Question | Expected | Found |
|---|---|---|
| Is there a discount on a replacement frame after a crash? | POL-003 | POL-001, FAQ-001, PRD-001, POL-002 |

If the deletion is intended, update the question file in the same commit.

## The whole system

Three repos work together. Each does one job, and each has one thing it refuses to do.

```mermaid
flowchart TD
    C([Customer]) <--> A[awc-langgraph-agent<br/>routes, answers and cites]
    F[Policies, guides<br/>and PDFs] --> P[awc-docs-pipeline<br/>checks, chunks and embeds]
    A -- SQL over MCP --> G[sqlguard-mcp<br/>checks and audits]
    A -- searches --> I[(Document index)]
    P -- publishes --> I
    G -- read-only login --> D[(SQL Server)]
```

| Repo | Job | Refuses to |
|---|---|---|
| [awc-langgraph-agent](https://github.com/mohsadiq/awc-langgraph-agent) | Answers customer questions from the database and the documents | Start a return, quote or escalation without a person's approval |
| [awc-docs-pipeline](https://github.com/mohsadiq/awc-docs-pipeline) | Keeps the document index up to date | Publish an index that no longer finds the right documents |
| [sqlguard-mcp](https://github.com/mohsadiq/sqlguard-mcp) | Runs the agent's SQL | Write to the database, or return emails, phone numbers or passwords |

## How it works

```mermaid
flowchart TD
    D[Data folder] --> S{Compare with<br/>the manifest}
    S -- nothing changed --> R[Report]
    S -- new, changed or deleted --> Q{Extract and check}
    Q -- bad file --> X[Quarantine, or keep<br/>the last good version]
    Q -- good file --> C[Split into chunks]
    C --> E[Embed and update<br/>a copy of the index]
    X --> E
    E --> H{Does search still find<br/>the right documents?}
    H -- yes --> P[Swap the copy in<br/>as the live index]
    H -- no --> K[Keep the old index]
    P --> R
    K --> R
```

The manifest is a small SQLite file inside the index folder. It records each file's hash, document ID, status and chunk count, plus the settings the index was built with.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), or an OpenAI API key instead of Ollama.

```bash
ollama pull nomic-embed-text
uv sync
uv run awc-docs-pipeline
```

This writes the index to `.chroma/` and a JSON and Markdown report to `reports/`. To change a setting, copy [.env.example](.env.example) to `.env`.

**Use OpenAI instead of Ollama:** turn on the OpenAI block in `.env` and add your key. The next run embeds every document again, because vectors from two models can't be mixed. The documents' text is sent to OpenAI.

| Exit code | Meaning |
|---|---|
| 0 | Published, or nothing to do |
| 1 | Error, such as Ollama not running, a missing API key or a damaged index |
| 3 | Rejected by the retrieval check |

**Add a document:** put Markdown in `data/docs/` with a `doc_id` in its front matter, or a PDF in `data/pdfs/` with the footer `Adventure Works Cycles - <doc_id> - Synthetic` on its first page. Then add a question that only it can answer to [evals/retrieval.jsonl](evals/retrieval.jsonl), so the check notices if it goes missing.

**Run the tests:** `uv run pytest`. They use a fake embedder, so they don't need Ollama.

### On GitHub

- [Update index](.github/workflows/update-index.yml) runs when documents or questions change on `main`, every night, and on demand. It keeps the published index in the Actions cache and posts the report to the job summary.
- [Demo](.github/workflows/demo.yml) does the four runs above on demand, and fails if any of them ends differently.

Both use OpenAI's `text-embedding-3-small`, so they need an `OPENAI_API_KEY` repository secret.

## Design decisions

- **Build a copy, then swap.** The live index is never edited, so a crash can't leave it half updated. If a run dies during the swap, the next one restores the old index.
- **Keep the manifest with the index.** They are copied and published together, so they can't disagree about what's indexed.
- **Check search, not just errors.** A run can finish without errors and still lose a document. The check needs only the embedding model, not an LLM.
- **Require a perfect score.** Losing a document can cost as little as one question out of 18, so a 90% minimum would let that through.
- **Let duplicates recover.** Quarantined files aren't retried until they change, except duplicates: when the original goes away, its copy takes over.
- **Fail on a damaged index.** Chroma silently starts an empty index if its files are missing, so the chunk count is compared with the manifest before any update.

## Limits

- **The check looks at document IDs, not answers.** It won't notice a document whose content got worse, or a poor copy that took over an ID. It also didn't catch bad chunk sizes when I tried them.
- **18 questions is a small set.** It covers each of the 12 good documents, but needs to grow with them.
- **A changed file is embedded again in full**, even for a one-word edit.
- **A running program keeps reading the old index** until it restarts.
- **No OCR.** Scanned PDFs are quarantined as `no_text`, unless they have some real text, such as a footer.
- **The PDF footer format is specific to these documents.** Other PDFs need a change in [loaders.py](src/awc_docs_pipeline/loaders.py).
- **The index on GitHub is only cached.** If the cache expires, the next run rebuilds it from scratch and says so.

## License

[MIT](LICENSE)
