# Report Assistant

Ask questions about company annual reports, and get answers with the exact page as evidence, or "The reports don't say".
It runs on an ordinary 8 GB PC with no graphics card.

**Status: in development.** The search is built and measured. Written answers come next, then the page to use it on.

## Results so far

How often the search finds the right page, on 50 questions agreed before it was built (10 of them have no answer, and are kept for the next stage):

| Search | Right page, one report (of 30) | Right page, comparing two (of 10) |
|---|---|---|
| Keyword search | 17 | 6 |
| Meaning search | 19 | 5 |
| Both, with the company's name left out | 22 | 7 |
| **With a re-ranker** | **25** | **8** |
| Target | 26 | 7 |

A search takes about 0.6 seconds. The target for one report was missed by one question. [The full results](docs/report-assistant-results.md) explain
each step, every miss and the limits of a test this small.

## How the search works

```
ADDING A REPORT
PDF -> text with page numbers -> short passages that never cross a page -> SQLite (words) and ChromaDB (embeddings)

ASKING A QUESTION
Question -> keyword search + meaning search -> combined by rank -> best 10 read again by the re-ranker -> best 3
```

| Part | Made with |
|---|---|
| Keyword search, and the record of reports | SQLite FTS5 |
| Embeddings and meaning search | ChromaDB, with bge-small-en-v1.5 embeddings |
| Re-ranker | ms-marco-MiniLM-L6-v2 |
| Running both models | ONNX Runtime, on the processor |
| Comparing test runs | Langfuse (optional) |

## Repeat the results

You need Linux, or Ubuntu under Windows (WSL), with Python 3.12, and about 2 GB of disk space.

1. Get the code and install it:

   ```bash
   git clone https://github.com/MSHAhmed88/report-assistant_RAG.git
   cd report-assistant_RAG
   python3 -m venv ~/report-env
   ~/report-env/bin/pip install -r requirements.txt
   ```

2. Download the two small models (about 220 MB):

   ```bash
   ~/report-env/bin/hf download BAAI/bge-small-en-v1.5 onnx/model.onnx tokenizer.json --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
   ~/report-env/bin/hf download cross-encoder/ms-marco-MiniLM-L6-v2 onnx/model.onnx tokenizer.json --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a
   ```

3. Make a folder for the reports:

   ```bash
   mkdir -p evals/workspace/documents
   ```

   Then download the six reports in a browser, from the links in [`evals/reports.toml`](evals/reports.toml). Microsoft's site refuses download tools.
   Save each one there under its id, for example `nvidia-2026.pdf`. Each file is checked, so you will be told if any are missing or different.

4. Run the test. The first run also builds the index, which took 5 to 10 minutes on the PC used here:

   ```bash
   bash scripts/run_retrieval_eval.sh
   ```

To run the code's own tests, use `~/report-env/bin/python -m pytest`. They don't need the reports.

## Langfuse (optional)

Every test run is saved on this PC. To also compare runs side by side in [Langfuse](https://langfuse.com), copy `.env.example` to `.env` and
fill in your project's two keys. Without keys, everything else works the same.

## More

- [Results of the search](docs/report-assistant-results.md)
- [What it will do, and why](docs/brief.md)
- [Design](docs/superpowers/specs/2026-12-27-report-assistant-design.md)
- [Build plan for this stage](docs/superpowers/plans/2026-12-27-report-assistant-1-search.md)
