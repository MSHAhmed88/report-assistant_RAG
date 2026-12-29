# Report Assistant

**Status:** design approved on 27 December 2026. The search, the answers and the page (tasks F to I) are built, and the search and answers are [measured](report-assistant-results.md).

## 1. Overview

Ask questions about company annual reports in plain English, and get answers that link to the exact page they came from.
If the reports don't contain the answer, the assistant says so.

Qwen and the search run on this PC. With Langfuse keys, questions, the passages found and answers are also sent to Langfuse Cloud, which is used for testing and traces.

**The problem it solves:** annual reports run to hundreds of pages. Analysts, auditors and lawyers need to find facts in them quickly and show where each one came from.

**How it works (RAG, retrieval-augmented generation):** the app searches the reports for the passages that best match the question, then gives those passages to Qwen to answer from.

## 2. What it must do

| A user can | Done when |
|---|---|
| Add and remove PDF reports | Removing a report also removes everything stored from it |
| Ask a question about one report or several | The user can see which reports were searched |
| See the evidence | Each answer names its report and page, and a click opens that page |
| Compare two years | The answer cites both reports, for example "What changed in the risks since 2023?" |
| Trust a refusal | The assistant says "The reports don't say" instead of guessing |
| See what happened | A trace shows the passages found, the passages used and the time each step took |

### Not in the first version

- Exact figures from tables. A small model often misreads them, so this comes after written sections work.
- Scanned reports, which are pictures of text and need OCR.
- Investment advice, share price predictions or live market data.
- Tools and multi-step actions, which belong to Project 3.

## 3. How a question travels

```
ADDING A REPORT
PDF -> text with page numbers -> short passages (chunks) -> embeddings -> index on disk

ASKING A QUESTION
Question -> keyword search + meaning search -> best 3 passages -> Qwen -> answer -> check citations -> page
```

- **Embedding:** a list of numbers that represents the meaning of a passage, so "money owed" can match "debt".
- **Hybrid search:** keyword search finds exact names and terms. Meaning search finds the same idea in other words. Using both covers more questions.
- **Citation check:** ordinary code, not Qwen, confirms that every cited passage was one Qwen was given. It can't prove that the passage supports the answer, so that is tested separately.

## 4. Proposed technology

| Part | Choice | Reason |
|---|---|---|
| Language model | Qwen3.5-2B Q4_K_M through llama.cpp | Already working |
| Interface | Gradio, inside a FastAPI app | Gradio is already working. FastAPI serves the PDF pages that citations open |
| PDF text | pypdf | Small, and keeps page numbers |
| Embeddings | A small model of about 30 million parameters, such as bge-small-en-v1.5, run with ONNX | Should fit in memory without installing PyTorch |
| Evaluation and traces | Langfuse Cloud, free plan | Compares versions side by side. Too big to run on this PC |
| Meaning search | ChromaDB, saved on this PC | Stores the embeddings and finds the closest passages |
| Keyword search and records | SQLite, with FTS5 | Ranks keyword matches, and holds the reports and passages. Local ChromaDB doesn't rank keywords |

These are starting points. F02 and G03 test them before the rest is built on top.

## 5. Limits set by this PC

The PC has an i5-8400T, 8 GB of memory and no graphics card. Ubuntu gets 3 GB, and about 2.2 GB of that was free with Qwen running.

**Space.** Qwen can hold 2,048 tokens at once, so every question has a budget:

| Part | Tokens (about) |
|---|---|
| Instructions | 250 |
| Question | 50 |
| 3 passages of 250 tokens | 750 |
| Reply | 400 |
| Spare | 600 |

**Time.** Qwen reads about 35 tokens a second here, so the 1,050 tokens before the reply take roughly **30 seconds**.
More passages would mean a longer wait. The page should therefore show the passages it found straight away, while Qwen is still reading.

## 6. Where things are saved

```
report-assistant_RAG/   its own GitHub repo
├── rag/
│   ├── ingest.py       PDF to passages
│   ├── embedder.py     text to embeddings
│   ├── keywords.py     SQLite: reports, passages and keyword search
│   ├── vectors.py      ChromaDB: embeddings and meaning search
│   ├── index.py        keeps the two in step, and combines their results
│   ├── answer.py       prompt, reply and citation check
│   ├── second_look.py  looks again before a refusal stands
│   ├── traces.py       a record of each question
│   ├── ask.py          asking from the command line
│   ├── app.py          what the page can do: add, remove, ask and stop
│   ├── page.py         the Gradio page
│   ├── show.py         answers, passages and traces as HTML
│   └── server.py       the FastAPI app
├── evals/              test questions for retrieval and answers
└── shared/             Qwen client and speed measurements, copied from Local AI Studio
```

Your PDFs, both databases and the question records go in `~/report-assistant-data`, outside the repo. Saving reports was found to freeze the app for
several seconds at a time when the databases were on the Windows drive.

The README will list where to download the same public reports, so that anyone can repeat the results.

## 7. Tasks

| ID | Task |
|---|---|
| **F** | **Prepare the reports** |
| F01 | Choose 3 to 5 public reports, including two years of the same company |
| F02 | Extract text with page numbers, and compare a sample with the PDF by eye |
| F03 | Split the text into passages |
| F04 | Write 50 test questions with the correct page for each |
| **G** | **Find the right passages** |
| G01 | Build keyword search and measure it |
| G02 | Build meaning search with ChromaDB and measure it |
| G02a | Check ChromaDB's fast search against an exact comparison of every passage |
| G03 | Combine them, and keep the combination only if it scores better |
| G04 | Add and remove reports cleanly |
| **H** | **Answer with evidence** |
| H01 | Write the prompt and fit the passages into the token budget |
| H02 | Add citations and the citation check |
| H03 | Refuse when the evidence is missing |
| H04 | Compare two reports |
| **I** | **Build the page** |
| I01 | Add report upload, the report list and removal |
| I02 | Show answers, passages and links that open the cited page |
| I03 | Show the trace of each answer |
| **J** | **Test and publish** |
| J01 | Run the full evaluation and read every answer |
| J02 | Write up the results, including what didn't work |
| J03 | Record a short demo and update the README |

F04 comes before any searching is built, so the questions can't be shaped to suit the search.

## 8. How success is measured

The 50 questions: 30 with an answer in one report, 10 that compare two reports, and 10 that the reports can't answer.

| Measure | Target |
|---|---|
| A correct page is among the 3 passages found (30 single-report questions) | 26 of 30 |
| Both correct pages are found (10 comparisons) | 7 of 10 |
| Refuses when the reports don't say | 9 of 10 |
| The cited passage supports the answer, judged by a person | 80% of answers |
| Citations that point to a passage Qwen wasn't given | 0 |
| Passages appear on the page | Within 2 seconds |
| First word of the answer | Within 35 seconds |

These targets are estimates and haven't been tested. If one is missed, the report will say so.

**The most important result is a before-and-after table:** keyword search alone, meaning search alone, then both. It shows which decisions helped, and by how much.

## 9. Main risks

| Risk | Response |
|---|---|
| Qwen ignores the passages and uses its own memory | Test questions whose answers it couldn't know, and check the evidence |
| PDF text comes out jumbled, especially from columns | F02 checks this first. Try another PDF library if needed |
| The wrong passage is found | Measure search separately, so it is clear whether search or Qwen failed |
| A report contains text that looks like instructions to the AI | Treat passages as quoted material only, and include a test for it |
| Memory runs out with Whisper loaded too | Measure early. Leave voice out of the report page if necessary |

## 10. What it demonstrates to an employer

- Building a complete RAG system, not only connecting a library
- Measuring search and answers separately
- Making choices from evidence and explaining the trade-offs
- Working within tight hardware limits
- Reporting weaknesses honestly
