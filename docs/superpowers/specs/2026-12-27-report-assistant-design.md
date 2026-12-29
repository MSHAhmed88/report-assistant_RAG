# Report Assistant - design (approved 2026-12-27)

**Changed since approval, at the user's request:** ChromaDB is a working part of the app, and the project has its own repo.
A re-ranker (`rag/reranker.py`) now rereads the best 10 passages, and the company's name is left out of the search text. [The results](../../report-assistant-results.md) explain why.

Builds on [the brief](../../brief.md), which holds the full task list, targets and risks.
Where the two differ, this document wins. Changes from the brief are listed at the end.

**Intent:** ask questions about annual reports in plain English and get answers with the exact page as evidence, or an honest
"The reports don't say". It is also a portfolio project, so measured results and clear trade-offs matter as much as the app.

**Goals**
- Qwen, both databases and the PDFs stay on this PC. Traces and test results also go to Langfuse Cloud.
- Every answer can be checked: report, page and passage are one click away.
- Search and answers are measured separately, with a before-and-after table.

**Not in this version:** exact figures from tables, scanned reports, investment advice, live data, agents, voice input.

**It has failed if** it gives a confident answer with a citation that doesn't support it, or if weak results are hidden.

## What the user sees

A separate page from the chatbot, using the same Qwen server.

1. **Reports:** a list with company and year, a button to add a PDF, and remove. A PDF with little or no text is refused, with
   the reason. The user confirms the company and year when adding, because PDFs often don't state them reliably.
2. **Question:** the user ticks which reports to search, then asks. The page says which were searched.
3. **Passages first:** the passages found appear within about 2 seconds, while Qwen is still reading.
4. **Answer:** streams in, with citations such as [1]. Each names its report and page, and opens the PDF there.
5. **Trace:** passages found, passages used, scores, and the time taken by each step.

**Comparing years.** One named topic at a time: "How did the cyber risk change since 2023?" gets two passages from each of two reports,
labelled by year. A broad question ("What changed in the risks?") gets a request to name a topic, because whole
sections don't fit in what Qwen can read. If only one report has evidence, the answer says so and doesn't claim that a topic was added or dropped.

**Refusing** happens in two places, and the trace says which:
- Code refuses, without calling Qwen, when no passage is close enough to the question.
- Qwen is told to reply "The reports don't say" when the passages don't contain the answer.

## How it works

| Part | Job |
|---|---|
| `rag/ingest.py` | PDF to passages of up to 250 tokens. A passage never crosses a page, so its citation is exact |
| `rag/embedder.py` | Turns text into embeddings, and counts tokens |
| `rag/keywords.py` | SQLite: the reports, the passages and keyword search |
| `rag/vectors.py` | ChromaDB: the embeddings and meaning search |
| `rag/index.py` | Adds, removes and searches, keeping both databases in step. Nothing outside it knows which databases are used |
| `rag/answer.py` | Builds the prompt, streams the reply, checks citations |
| `rag/app.py` | What the page can do: list, add and remove reports, ask, and stop |
| `rag/page.py` | The Gradio page |
| `rag/show.py` | Turns answers, passages and traces into safe HTML |
| `rag/server.py` | The FastAPI app: runs the Gradio page inside it and serves the PDFs that citations open |

- **One program:** FastAPI and Gradio run in the same process, because memory is tight. Only the page and the PDFs are served; there is no
  public question-answering API in this version.
- **Two databases, two jobs:** SQLite holds the reports, passages and FTS5 keyword index. ChromaDB holds one embedding per passage, under the same id.
  SQLite is the record of what exists: a passage that is only in ChromaDB is never shown.
- **Keeping them in step:** they can't share one transaction. Adding writes to both and commits SQLite last, undoing ChromaDB if anything fails.
  Removing deletes from SQLite first, then ChromaDB, the PDF and any traces that quote it. Starting the app clears leftovers from a crash.
- **Meaning search:** bge-small-en-v1.5 (384 numbers per passage) through ONNX. The app makes the embeddings itself and gives them to ChromaDB, which runs
  inside the app and saves to disk. It compares by cosine similarity and searches only the ticked reports.
- **Combining (G03):** reciprocal rank fusion, which merges the two lists by position, so their different scores needn't be made comparable.
- **Page numbers:** the PDF's own page position opens the link. The printed number is shown too when it can be read.
- **Security:** the page listens on 127.0.0.1 only. The PDF route accepts a report's id, never a file path. Passages are marked as quoted material in the prompt.

**Token budget (2,048)**

| | One report | Comparison |
|---|---|---|
| Instructions and question | 300 | 300 |
| Passages | 3 x 250 = 750 | 4 x 250 = 1,000 |
| Reply | 400 | 400 |
| Spare | 598 | 348 |

Qwen's own tokenizer does the final count, through the existing client. If it doesn't fit, the lowest-ranked passage is dropped and the trace says so.

## Checking ChromaDB's search (G02a)

ChromaDB finds the closest passages approximately, which is what makes it fast on large collections. For the 30 single-report questions, compare its top 3 with an exact
comparison of every passage. Report the overlap, the correct pages found and the search time for both. If the overlap is below 95%, raise ChromaDB's `ef_search` setting.

## Measuring

The 50 questions and the brief's targets stand, with these additions:
- **Wrong refusals:** no more than 4 of the 40 answerable questions. Otherwise, an assistant that always refuses would score 10 of 10 on refusals.
- **Tuning is kept apart:** the "close enough" limit is set on 10 to 15 extra practice questions, never on the 50.
- **Comparisons get their own time target:** first word within 45 seconds. At the 32 tokens a second measured in Project 1, 1,300 tokens take about 41.
- **Search is scored three ways:** keyword, meaning and both, all on the same questions.

### Langfuse (chosen by the user)

Langfuse stores the test questions, runs the experiments, shows two versions side by side, records the user's marks, and traces questions asked on the page.

- **Langfuse Cloud, free plan.** It lists 50,000 units a month, far more than this project should need.
  Running it here isn't practical: its documentation recommends 4 processor cores and 16 GB of memory, and this PC has 8 GB.
- **What is sent:** questions, the passages found, answers, scores and timings, from test runs and from the page. Whole PDFs are not uploaded.
  The page says when sending is on, so nobody adds a confidential report by mistake.
- **Works without it:** every trace and test run is saved on this PC first, then sent. With no Langfuse keys, or no internet, everything still runs,
  so employers can repeat the tests without an account. It also protects the evidence, because the free plan shows only 30 days of data.
- **Removing a report** also asks Langfuse to delete the traces that quote it. If that fails, the page says so.
- **One question at a time:** Langfuse runs up to 50 at once by default, but Qwen handles one.
- **Scores:** correct page found, valid citations, correct refusal and wrong refusal are calculated by our own code. The user marks whether the passage supports the answer.
  Langfuse's AI judges are not used: they need another AI model, and a person's marks are stronger evidence.
- **Account and keys:** the user creates the account and puts the keys in a `.env` file, which is kept off GitHub.

## Showing the results to employers

- **README, first screen:** the before-and-after search table, then supported citations, correct refusals and wrong refusals, each with its target, including any missed.
- **Evidence in the repo:** the 50 questions with their correct pages, the answers from the final run and the user's marks. These go in
  `evals/published/`, because `evals/results/` is not on GitHub. They contain only short quotes from public reports.
- **One command** reruns the evaluation, after downloading the reports from the listed links.
- **Failures:** at least three real ones, each traced to the search, the PDF text or Qwen.
- **Who judged:** the user marks whether each cited passage supports its answer. If an AI helps, the write-up says so. It also states that 50 questions is a small sample.
- **Langfuse:** screenshots of the experiment comparison and one failed question's trace, since the originals expire from view.
- **Demo:** two minutes at most, including one refusal.

## Its own repo

The project lives in its own folder, with its own [GitHub repo](https://github.com/MSHAhmed88/report-assistant_RAG) and its own Python environment, `~/report-env`.
The Qwen client, speed measurements and start script are copied from Local AI Studio, so the repo works by itself. A later fix to one copy must be made in the other too.
Both apps use the same Qwen server, one at a time.

## Order of work

F (reports and questions), G (search), H (answers), I (page), J (test and publish), as in the brief. The page waits until search has been measured.
The user chooses the companies and approves the test questions, because they will need to judge the answers.

## Approaches considered

**Index**
1. ChromaDB for meaning and SQLite for keywords - *chosen by the user*. Uses a well-known vector database and still has ranked keyword search. The cost is two stores to keep in step, more packages and more memory.
2. SQLite for both - simpler, with removal in one step, and fast enough at this size. This was the first choice, later replaced.
3. ChromaDB for both - its ranked keyword search is Cloud-only for now.

**Comparing years**
1. One topic, two passages per report - *chosen by the user*. Fits the budget and can be measured.
2. Read whole sections in stages - answers broad questions, but takes many minutes and small mistakes add up.
3. No comparisons - simplest, but loses the best demonstration.

**Page**
1. Gradio for the page, inside a FastAPI app that serves the PDFs - *chosen by the user*. Gradio already depends on FastAPI, so there is nothing new to install.
2. A FastAPI service with a hand-written front end - shows API skills, but adds a lot of work that isn't about RAG.

**Evaluation tool**
1. Langfuse Cloud, with local copies - *chosen by the user*, who dropped the rule that nothing leaves this PC.
2. Langfuse on this PC - needs about twice the memory the PC has.
3. The Project 1 runner alone - fully local, but has no side-by-side view and doesn't show employers a known tool.

## Checked on this PC, 27 December 2026

- SQLite 3.45.1 in the Ubuntu environment supports FTS5 with ranked results.
- ChromaDB 1.5.9, Langfuse 5.3, Gradio 6.34 and pypdf 7.4 can be installed together without conflicts. This was a trial run: nothing is installed yet.
- Not yet measured: memory with ChromaDB, the embedding model and Qwen loaded together, embedding speed, and how cleanly pypdf reads the chosen reports.

## Changes from the brief

1. Comparisons cover one named topic and use 4 passages, not 3.
2. Wrong refusals are measured, and practice questions are kept apart from the 50.
3. Comparisons have their own time target.
4. ChromaDB does the meaning search and SQLite the keyword search. G02a checks ChromaDB against an exact comparison.
5. Voice is left out of the report page from the start.
6. FastAPI runs the app and serves the PDFs, with the Gradio page inside it.
7. The final evaluation evidence is published in `evals/published/`.
8. Langfuse Cloud is used for test runs and traces. The rule that nothing leaves this PC is dropped.

## Agreed before stage 2, after a trial with Qwen

1. The user gives each answer two marks: whether the cited passage supports it (80%), and whether it correctly answers the question (28 of the 40 with an answer).
2. The target for wrong refusals stays at 4 of 40, but it will probably be missed: the search finds no answer for 8 of the 40, and an honest assistant should refuse those.
   The results show how many refusals happened when the answer was in the passages, and when it wasn't.
3. Code refuses only questions that have nothing to do with the reports. Search scores can't tell when an answer is missing, so Qwen makes every other refusal.
4. Eight more practice questions with no answer are added, for tuning refusals.
5. Every figure in an answer is looked for in the passages, and a question can be asked from the command line before the page exists.

## Agreed for stage 3, the page

1. One question at a time, not a chat. Qwen has no room for earlier answers as well as the passages.
2. One report, or two to compare. Nothing else has been tested.
3. Removing a report also deletes its copies in Langfuse, if the key allows it. Otherwise the page says that they remain.
4. Requests from other websites, or under another host name, are refused, because a browser runs those sites on this PC too.
5. Measured on the page: passages in 0.6 to 1.2 seconds, first word in 21 to 29 seconds for one report and 32 to 38 for two, and the same answers, word for word, to 10 practice questions as from the command line.
   The very first question after adding six reports took 43 seconds. The app then used less memory after a change, so that Qwen stays loaded.

## Left to the builder

Passage overlap, the prompt's wording, the "close enough" limit, page layout (following the chatbot's style), and the name of the start script.
