# Report Assistant, stage 1: reports and search - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** find the right page of an annual report for a question, and prove with 50 agreed questions how often it works.

**Architecture:** PDFs become passages that never cross a page. SQLite holds the reports, passages and keyword index; ChromaDB holds the embeddings. `rag/index.py` keeps the two in step. An evaluation runner scores keyword search, meaning search and both on the same questions, saves the results locally, then copies them to Langfuse if keys are present.

**Tech Stack:** Python 3.12 in `~/report-env` (Ubuntu-24.04), pypdf, SQLite FTS5, ChromaDB 1.5, onnxruntime with bge-small-en-v1.5, NumPy, Langfuse SDK 5, pytest.

**Spec:** `../specs/2026-12-27-report-assistant-design.md`, and the brief `../../brief.md`

## The three stages

Each stage gets its own plan, because the later ones depend on what the earlier ones measure.

| Stage | Brief tasks | Ends with |
|---|---|---|
| **1. Reports and search (this plan)** | F01-F04, G01-G04, G02a | The before-and-after search table |
| 2. Answers | H01-H04 | Cited answers and refusals, scored on the 50 questions; Langfuse traces, and deleting them with their report |
| 3. Page and publishing | I01-I03, J01-J03 | The FastAPI and Gradio page, the README results and the demo |

Stage 1 has no page. It is run with commands, and Qwen need not be running.

## Global Constraints

- The repo root is this repo's own folder. Commit the documents to `main`, then work on a branch named `search`. Commit after each task. Push only when the user asks.
- Don't change anything in the chatbot's folder, `../Local_ai`. Its code may be read and copied.
- Run everything from the repo root in Ubuntu-24.04 with `~/report-env/bin/python`. Tests: `~/report-env/bin/python -m pytest`.
- A passage has at most 250 tokens and never crosses a page.
- Pages are counted from 1 by their position in the PDF. The printed page label is stored separately.
- ChromaDB does the meaning search and SQLite the keyword search. Only `rag/keywords.py` imports `sqlite3`, only `rag/vectors.py` imports `chromadb`, and everything else uses `rag/index.py`.
- SQLite is the record of what exists. The two databases share passage ids, and a passage found only in ChromaDB is never shown.
- ChromaDB 1.5.9 or later, run inside the app and saved to disk. The app gives it embeddings; it must never download or run a model of its own.
- Test questions are agreed before any search code is written (F04 before G01). Never tune anything on the 50; use the practice questions.
- Tests need no internet, no model file and no Langfuse account.
- Results are saved on this PC before anything is sent to Langfuse. Without keys, sending is skipped and the run still succeeds.
- Not on GitHub: PDFs, indexes, traces, `evals/results/`, `.env`.
- Errors a user could see are plain English, in the style of `LLMError` in the chatbot's `shared/llm_client.py`.
- Comments explain why, in the plain style of the existing code.

## Review Focus

Each of these has a test in the task named.

1. A question containing `"`, `*`, `AND` or `-` breaks FTS5's query language; it should search normally (Task 5).
2. A report where most pages are scanned looks added but can't be searched; it should be refused with the reason (Task 1).
3. The same PDF is added twice, so the top 3 fills with copies; the second should be refused (Task 5).
4. A PDF is password-protected or damaged; the user should get a clear message and nothing should be half-saved (Tasks 1 and 5).
5. The app stops halfway through adding or removing a report, leaving the two databases out of step; the next start should clear the leftovers (Task 5).
6. A question has no useful words, such as "What is it?"; keyword search should return nothing rather than fail (Task 5).

## Files

| File | Job |
|---|---|
| `rag/ingest.py` | PDF to pages to passages |
| `rag/embedder.py` | Text to embeddings, and token counting |
| `rag/keywords.py` | SQLite: reports, passages and keyword search |
| `rag/vectors.py` | ChromaDB: embeddings and meaning search |
| `rag/index.py` | Adding, removing and searching across both |
| `evals/reports.toml` | The public reports: company, year, link, checksum |
| `evals/retrieval.toml` | The 50 questions and 12 practice questions |
| `evals/questions.py` | Loads the questions and checks them against the PDFs |
| `evals/build_index.py` | Builds the evaluation index from `reports.toml` |
| `evals/retrieval.py` | Scores the search |
| `evals/langfuse_copy.py` | Copies a saved run to Langfuse |
| `evals/exact_check.py` | Checks ChromaDB's search against an exact comparison |
| `tests/pdfs.py`, `tests/fake_embedder.py` | Small PDFs and a predictable embedder for tests |

The evaluation keeps its own PDFs and index in `evals/workspace/` (ignored by git), so reports added on the page later can't change the scores.

---

### Task 1: PDF to passages (F02, F03)

**Files:**
- Create: `README.md`, `requirements.txt`, `.gitignore`, `.gitattributes`, `rag/__init__.py`, `evals/__init__.py`, `tests/__init__.py`, `rag/ingest.py`, `tests/pdfs.py`, `tests/test_ingest.py`

**Interfaces:**
- Produces, in `rag/ingest.py`:
  - `class ReportError(Exception)`: a problem described in words that can be shown to the user
  - `@dataclass(frozen=True) Page(number: int, label: str | None, text: str)`
  - `@dataclass(frozen=True) Passage(page: int, label: str | None, text: str)`
  - `read_pages(pdf: Path) -> list[Page]`
  - `split_pages(pages: list[Page], count_tokens: Callable[[str], int], limit: int = 250, overlap: int = 40) -> list[Passage]`
- Produces, in `tests/pdfs.py`: `make_pdf(path: Path, pages: list[str], password: str | None = None) -> Path`

- [ ] **Step 1: Set up the repo.**
  - Git is already set up, with `main` and `origin`. Confirm that `git config user.email` is a GitHub `noreply` address before the first commit, because the repo is public.
  - Make `~/report-env` with `python3 -m venv`. `requirements.txt`: `pypdf>=7.4,<8`, `chromadb>=1.5.9,<2`, `onnxruntime>=1.32,<2`, `tokenizers`, `huggingface_hub>=2.8,<3`, `numpy>=2,<3`, `pytest>=9,<10`, and `fpdf2>=2.9,<3  # makes small PDFs for the tests`. Install, then run `pip check`. Expected: no broken requirements.
  - `.gitignore`: `__pycache__/`, `.pytest_cache/`, `rag/documents/`, `rag/index/`, `rag/traces/`, `evals/workspace/`, `evals/results/`, `.env`. Confirm that `git check-ignore rag/index.py` prints nothing: the folder is ignored, the module isn't.
  - `.gitattributes`: `* text=auto eol=lf`, because the code runs in Linux.
  - `README.md`: the name, one sentence on what it does, "Status: in development", and links to the brief and design.
  - Commit these with `docs/` to `main` as "Start Report Assistant", then create the `search` branch.

- [ ] **Step 2: Write the failing tests.** `words = lambda text: len(text.split())` stands in for the token counter.

```python
def test_pages_are_counted_from_one(tmp_path):
    pages = read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A, LONG_B]))   # each over 100 characters
    assert [p.number for p in pages] == [1, 2]
    assert "Alpha" in pages[0].text and "Beta" in pages[1].text

def test_scanned_report_is_refused(tmp_path):
    with pytest.raises(ReportError, match="pictures"):
        read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A, "", "", ""]))

def test_password_protected_report_is_refused(tmp_path):
    with pytest.raises(ReportError, match="password"):
        read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A], password="x"))

def test_file_that_is_not_a_pdf_is_refused(tmp_path):
    file = tmp_path / "a.pdf"; file.write_bytes(b"not a pdf")
    with pytest.raises(ReportError, match="could not be read"):
        read_pages(file)

def test_passages_stay_within_the_limit_and_one_page():
    pages = [Page(1, "i", "One two three. " * 100), Page(2, "ii", "Four five six. " * 100)]
    passages = split_pages(pages, words, limit=50, overlap=10)
    assert all(words(p.text) <= 50 for p in passages)
    assert not any("One" in p.text and "Four" in p.text for p in passages)
    assert {(p.page, p.label) for p in passages} == {(1, "i"), (2, "ii")}

def test_neighbouring_passages_overlap():
    text = " ".join(f"Sentence number {i}." for i in range(40))
    first, second = split_pages([Page(1, None, text)], words, limit=30, overlap=10)[:2]
    assert first.text.split(". ")[-1].rstrip(".") in second.text

def test_one_very_long_sentence_is_still_split():
    assert all(words(p.text) <= 50 for p in split_pages([Page(1, None, "word " * 500)], words, limit=50))

def test_blank_pages_give_no_passages():
    assert split_pages([Page(1, None, "  \n ")], words) == []
```

- [ ] **Step 3: Run** `~/report-env/bin/python -m pytest tests/test_ingest.py`. Expected: fails, `rag.ingest` not found.

- [ ] **Step 4: Implement `read_pages`.** Use `PdfReader` and its `page_labels`. Refuse a report when more than half its pages have fewer than 100 characters of text. Messages: "This report is mostly pictures of text, which can't be searched yet.", "This PDF is protected by a password.", "This PDF could not be read. It may be damaged."

- [ ] **Step 5: Implement `split_pages`.** Split each page into sentences, and add them until the next would pass the limit. Start the next passage with the last whole sentences that fit in `overlap`. Cut a sentence longer than the limit between words. Collapse repeated spaces, and keep line breaks out of passages.

- [ ] **Step 6: Run the tests.** Expected: all pass.

- [ ] **Step 7: Commit** "Turn PDF reports into passages with page numbers".

---

### Task 2: Choose the reports and check their text (F01, F02) - needs the user

**Files:**
- Create: `evals/reports.toml`, `evals/show_pages.py`, `evals/reports.py`, `tests/test_reports.py`

**Interfaces:**
- Consumes: `read_pages`
- Produces, in `evals/reports.py`:
  - `WORKSPACE: Path` = `evals/workspace`
  - `@dataclass(frozen=True) PublicReport(id: str, company: str, year: int, url: str, sha256: str)`, with a `pdf` property returning `WORKSPACE / "documents" / f"{id}.pdf"`
  - `load_reports(file: Path = ...) -> list[PublicReport]`
  - `check_download(report: PublicReport) -> None`, which raises `ReportError` if the file is missing or its checksum differs

- [ ] **Step 1: The user chooses 3 to 5 reports** in a field they would like to work in. They must be public, in English, contain real text rather than scans, and include two years of the same company. Suggest options, but the choice is the user's.

- [ ] **Step 2: Download them.** Show the user each file's name, source and size and get a yes before downloading. Save as `evals/workspace/documents/<id>.pdf`, with ids like `acme-2025`. Record each in `reports.toml` as a `[[report]]` with `id`, `company`, `year`, `url`, `sha256`.

- [ ] **Step 3: Write the failing tests**, using a temporary `reports.toml`: loading returns the fields above; two reports with the same id raise `ReportError` matching "twice"; `check_download` on a missing file raises `ReportError` containing the url; a changed file raises `ReportError` matching "different".

- [ ] **Step 4: Implement `evals/reports.py`,** and `evals/show_pages.py`, run as `python -m evals.show_pages acme-2025 12 40`, which prints the extracted text of those pages. Run the tests. Expected: pass.

- [ ] **Step 5: Compare text with the PDF by eye.** For each report, pick 10 pages: 4 narrative, 3 with columns, 2 risk pages, 1 with a table. The user or implementer compares each with the PDF. A page fails if sentences from different columns are mixed or words are missing. Tables may be untidy, because exact table figures are out of scope.

- [ ] **Step 6: Decision.** If a report has 2 or more failed pages of the 9 without tables, stop and compare the same pages using `pypdfium2`. Use whichever library has fewer failures, behind the same `read_pages`. Tell the user which was chosen and why.

- [ ] **Step 7: Commit** "Choose the public reports and check their text". Include the failed-page counts in the message.

---

### Task 3: Agree the test questions (F04) - needs the user

**Files:**
- Create: `evals/retrieval.toml`, `evals/questions.py`, `tests/test_questions.py`

**Interfaces:**
- Consumes: `load_reports`, `check_download`, `read_pages`
- Produces, in `evals/questions.py`:
  - `@dataclass(frozen=True) Expected(report: str, pages: tuple[int, ...], quote: str)`
  - `@dataclass(frozen=True) Question(id: str, kind: str, split: str, question: str, reports: tuple[str, ...], expected: tuple[Expected, ...])`. `kind` is `single`, `comparison` or `unanswerable`; `split` is `test` or `practice`; `reports` are the ones the user would tick
  - `load_questions(file: Path = ..., split: str | None = None) -> list[Question]`
  - `find_problems(questions: list[Question], text: Callable[[str, int], str]) -> list[str]`, where `text(report_id, page)` returns a page's text

- [ ] **Step 1: Write the failing tests** for `find_problems`. It returns one message per problem, and `[]` when all is well:

```python
@pytest.mark.parametrize("change, message", [
    ({"expected": ()}, "no expected page"),                       # single
    ({"kind": "comparison"}, "two reports"),                      # comparison with one report
    ({"kind": "unanswerable"}, "should have no expected page"),
    ({"expected": (Expected("acme-2025", (2,), "not on that page"),)}, "quote not found"),
    ({"expected": (Expected("other-2025", (1,), "net debt fell"),)}, "not one of its reports"),
])
def test_each_mistake_is_named(change, message):
    problems = find_problems([replace(GOOD, **change)], lambda report, page: "Net debt  fell\nsharply.")
    assert len(problems) == 1 and message in problems[0]

def test_quote_ignores_spacing_and_capitals():
    assert find_problems([GOOD], lambda report, page: "Net debt  fell\nsharply.") == []   # GOOD quotes "net debt fell"

def test_duplicate_ids_are_named(): ...   # two copies of GOOD: one problem containing "twice"
```

- [ ] **Step 2: Implement `evals/questions.py`** with a `python -m evals.questions` command that checks the real file and prints the problems, or the counts by split and kind. Run the tests. Expected: pass.

- [ ] **Step 3: Draft the questions** by reading the reports, not by searching with any code from this project.
  - Test: 30 single, 10 comparison, 10 unanswerable. Practice: 8 single, 2 comparison, 2 unanswerable.
  - At least 10 of the 30 single questions avoid the report's own wording, so that they test meaning.
  - List every page that fully answers a question, not only the first.
  - Comparisons name one topic. At least 5 unanswerable questions are about something a reader would expect to find.
  - No question depends on a figure found only in a table.
  - Quotes are under 15 words.

- [ ] **Step 4: Run** `python -m evals.questions`. Expected: `test: 30 single, 10 comparison, 10 unanswerable. practice: 8 single, 2 comparison, 2 unanswerable. No problems.`

- [ ] **Step 5: The user reviews all 62 questions** and corrects any. For each unanswerable one, search the PDF for its key words first, to confirm that the answer really is absent.

- [ ] **Step 6: Commit** "Agree 50 test questions before building search". From here the 50 change only to correct a mistake, and each correction is recorded in the commit message.

---

### Task 4: Embeddings

**Files:**
- Create: `rag/embedder.py`, `tests/fake_embedder.py`, `tests/test_embedder.py`

**Interfaces:**
- Produces, in `rag/embedder.py`: `class Embedder` with `SIZE = 384`, `embed_passages(texts: list[str]) -> np.ndarray` (shape `(n, 384)`, float32, each row of length 1), `embed_question(text: str) -> np.ndarray` (shape `(384,)`), `count_tokens(text: str) -> int`
- Produces, in `tests/fake_embedder.py`: `class FakeEmbedder` with the same methods, no model, and an axis for each concept, so "debt", "owed" and "borrowings" are close, "cyber" and "hackers" are close, and unrelated words are not. `count_tokens` counts words

- [ ] **Step 1: Download the model** (133 MB, MIT licence) after the user agrees:
  `~/report-env/bin/hf download BAAI/bge-small-en-v1.5 onnx/model.onnx tokenizer.json --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`

- [ ] **Step 2: Write the failing tests.** Mark them to skip, with the download command as the reason, when the model isn't on this PC.

```python
def test_meaning_beats_shared_words(embedder):
    question = embedder.embed_question("How much money does the company owe?")
    debt, other = embedder.embed_passages(["Total borrowings were lower at year end.", "The company opened a new office."])
    assert question @ debt > question @ other

def test_embeddings_have_length_one(embedder):
    rows = embedder.embed_passages(["short", "a much longer passage " * 40])
    assert rows.shape == (2, 384) and np.allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-5)

def test_padding_does_not_change_an_embedding(embedder):
    alone = embedder.embed_passages(["net debt"])[0]
    assert np.allclose(alone, embedder.embed_passages(["net debt", "long " * 200])[0], atol=1e-4)
```

- [ ] **Step 3: Implement `Embedder`.** Load from the local cache only (`hf_hub_download(..., local_files_only=True)`), with 3 threads and batches of 16. Use the first token's output, then scale to length 1. `embed_question` puts `Represent this sentence for searching relevant passages: ` in front; passages get no prefix. If the model is missing, raise `ReportError` giving the download command.

- [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Measure memory with Qwen running.** Ask first if Qwen or WatchTower is already in use. Start Qwen with the chatbot's `scripts/start_qwen.sh`. In one Python process, load the embedder, embed 200 passages and store them in a temporary ChromaDB collection. Note the lowest `MemAvailable` in `/proc/meminfo`, passages per second, and how much ChromaDB alone added. Keep the collection in `evals/workspace/`, then reopen it from a second process: the repo is on a Windows drive, where databases used from Ubuntu can be slow or fail to lock. If it fails or a search takes over half a second, tell the user, and keep the databases in Ubuntu's own `~/report-assistant-data` instead. If less than 800 MB stays free, tell the user before continuing; the first thing to try is a smaller 8-bit version of the model.

- [ ] **Step 6: Commit** "Add embeddings with bge-small", with the three measurements in the message.

---

### Task 5: Save, remove and search by keyword (G01, G04)

**Files:**
- Create: `rag/keywords.py`, `rag/vectors.py`, `rag/index.py`, `tests/test_index.py`

**Interfaces:**
- Consumes: `read_pages`, `split_pages`, `ReportError`, an embedder
- Produces, in `rag/vectors.py`: `class VectorStore(folder: Path)`
    - `add(report_id: int, passage_ids: list[int], embeddings: np.ndarray) -> None`
    - `remove(report_id: int) -> None`
    - `report_ids() -> set[int]`
    - `closest(embedding: np.ndarray, report_ids: list[int], limit: int) -> list[tuple[int, float]]`: passage id and similarity, best first
- Produces, in `rag/keywords.py`: `class PassageStore(db: Path)`, used only by `rag/index.py`, which holds all the SQL
- Produces, in `rag/index.py` (`Report` and `Hit` are defined in `rag/keywords.py` and imported here):
  - `@dataclass(frozen=True) Report(id: int, company: str, year: int, pages: int, passages: int)`
  - `@dataclass(frozen=True) Hit(passage_id: int, report_id: int, page: int, label: str | None, text: str, score: float)`; a higher score is always better
  - `class ReportIndex(folder: Path, embedder)`: keeps `folder/index/reports.db`, `folder/index/chroma/` and `folder/documents/<id>.pdf`. Attributes: `folder`, `embedder`, `passages` (a `PassageStore`) and `vectors` (a `VectorStore`)
    - `add(pdf: Path, company: str, year: int) -> Report`
    - `reports() -> list[Report]`
    - `remove(report_id: int) -> None`
    - `pdf_path(report_id: int) -> Path`
    - `search_keywords(question: str, report_ids: list[int], limit: int) -> list[Hit]`

- [ ] **Step 1: Write the failing tests** with `FakeEmbedder` and `make_pdf`:

```python
def test_keyword_search_finds_the_page(index, acme): ...          # "cyber" is on page 2 only: hits[0].page == 2
def test_only_chosen_reports_are_searched(index, acme, other): ...  # every hit has acme.id
def test_word_endings_match(index, acme): ...                      # "risk" finds "risks"

@pytest.mark.parametrize("question", ['"cyber', "cyber AND (", "cyber*", "cyber - risk", "NEAR(cyber", "cyber's risk?"])
def test_punctuation_cannot_break_the_search(index, acme, question):
    assert index.search_keywords(question, [acme.id], 3)[0].page == 2

@pytest.mark.parametrize("question", ["", "What is it?", "???"])
def test_no_useful_words_finds_nothing(index, acme, question):
    assert index.search_keywords(question, [acme.id], 3) == []

def test_same_pdf_cannot_be_added_twice(index, pdf):
    index.add(pdf, "Acme", 2025)
    with pytest.raises(ReportError, match="already"):
        index.add(pdf, "Acme", 2024)

def test_removing_leaves_nothing_behind(index, acme, other):
    pdf = index.pdf_path(acme.id)
    index.remove(acme.id)
    assert not pdf.exists() and [r.id for r in index.reports()] == [other.id]
    assert row_counts(index) == counts_with_only(other)   # reports, passages and keyword rows in SQLite
    assert index.vectors.report_ids() == {other.id}

def test_failed_add_saves_nothing(index, pdf):
    index.embedder.embed_passages = fails
    with pytest.raises(RuntimeError):
        index.add(pdf, "Acme", 2025)
    assert index.reports() == [] and list((index.folder / "documents").iterdir()) == []

def test_failed_save_is_undone_in_both(index, pdf):
    # ChromaDB accepts the embeddings, then SQLite fails to commit
    index.passages.commit = fails
    with pytest.raises(RuntimeError):
        index.add(pdf, "Acme", 2025)
    assert index.reports() == [] and index.vectors.report_ids() == set()

def test_leftovers_from_a_crash_are_cleared_at_the_next_start(tmp_path, index, acme):
    index.vectors.add(99, [9999], np.eye(1, 384, dtype="float32"))   # in ChromaDB only
    (index.folder / "documents" / "99.pdf").write_bytes(b"leftover")
    again = ReportIndex(index.folder, FakeEmbedder())
    assert again.vectors.report_ids() == {acme.id} and not (index.folder / "documents" / "99.pdf").exists()

def test_index_survives_a_restart(tmp_path, pdf): ...   # a second ReportIndex on the same folder lists the report
```

- [ ] **Step 2: Implement.** SQLite tables: `reports` (with a unique `sha256`), `passages`, and an FTS5 table using `tokenize='porter unicode61'` whose rowid is the passage id. ChromaDB: one collection, cosine distance, `embedding_function=None`, ids `str(passage_id)`, and metadata `{"report_id": ...}`. Similarity is 1 minus its distance.
  - `add` reads, splits and embeds first. Then, inside one SQLite transaction, it inserts the rows, copies the PDF, adds the embeddings to ChromaDB and commits last. On any error it rolls back, then removes the report's embeddings and PDF.
  - `remove` commits the SQLite deletion first, so the report disappears at once, then clears ChromaDB and the PDF.
  - Opening a `ReportIndex` deletes embeddings and PDFs whose report isn't in SQLite. A report in SQLite with no embeddings raises `ReportError` saying to add it again. Only one process may use a folder at a time, or this could remove a report another process is adding.
  - Open an SQLite connection for each operation, because the page will use several threads; share one ChromaDB client, and add embeddings in batches no larger than its `get_max_batch_size()`. Never reuse a removed report's id (`AUTOINCREMENT`).
  - `search_keywords`: take the words from the question, drop common ones (a short list in the file: what, is, it, the, did, how and similar), quote each, and join with `OR`. Return `-bm25()` as the score.

- [ ] **Step 3: Run the tests.** Expected: pass.

- [ ] **Step 4: Commit** "Save, remove and keyword-search reports".

---

### Task 6: Measure keyword search (G01)

**Files:**
- Create: `evals/build_index.py`, `evals/retrieval.py`, `scripts/run_retrieval_eval.sh`, `tests/test_retrieval.py`

**Interfaces:**
- Consumes: `ReportIndex`, `load_reports`, `load_questions`
- Produces:
  - `evals/build_index.py`: `build() -> tuple[ReportIndex, dict[str, int]]`, mapping `reports.toml` ids to index ids. It rebuilds the whole index if the reports, passage limit, overlap or model have changed
  - `evals/retrieval.py`:
    - `find(index, question: Question, ids: dict[str, int], method: str) -> list[Hit]`: 3 hits for single and unanswerable questions; for comparisons, 2 from each report
    - `is_found(question: Question, hits: list[Hit], ids: dict[str, int]) -> bool | None`: `None` for unanswerable; single needs any expected page; comparison needs an expected page from both reports
    - `run(index, questions: list[Question], ids: dict[str, int], methods: list[str], results: Path) -> Path`: saves and returns `retrieval-<time>.json`

- [ ] **Step 1: Write the failing tests** for `is_found` and `find`: right page in the wrong report is `False`; a second acceptable page is `True`; a comparison with one of two pages is `False`; a comparison always gets 2 hits from each report, even when one report has the 4 best; unanswerable is `None`.

- [ ] **Step 2: Implement.** The saved JSON holds the settings (model revision, limit, overlap, method), then for each method and question: hits with report, page and score, `found`, and seconds. Print this table, and list every miss with the expected and found pages:

```
                 single (30)   comparison (10)   typical seconds
keyword             ../30            ../10             ...
```

  `scripts/run_retrieval_eval.sh` changes to the repo root and runs `~/report-env/bin/python -m evals.retrieval "$@"`. Options: `--split practice` (the default is `test`), `--method keyword` and `--all-reports`, which searches every report instead of the ticked ones to show how much ticking helps.

- [ ] **Step 3: Run the tests, then the practice questions, then the 50.** Record the score as it is. Don't change the search in response to the 50.

- [ ] **Step 4: Commit** "Measure keyword search", with the score in the message.

---

### Task 7: Meaning search with ChromaDB (G02, G02a)

**Files:**
- Create: `evals/exact_check.py`, `tests/test_exact_check.py`
- Modify: `rag/index.py`, `rag/vectors.py`, `evals/retrieval.py`, `tests/test_index.py`

**Interfaces:**
- Consumes: `VectorStore.closest`, `Embedder.embed_question`
- Produces: `ReportIndex.search_meaning(question: str, report_ids: list[int], limit: int) -> list[Hit]`, scored by cosine similarity; method name `meaning` in the runner; `VectorStore.all(report_ids: list[int]) -> tuple[list[int], np.ndarray]`, passage ids and their embeddings; in `evals/exact_check.py`, `overlap(exact: list[int], found: list[int]) -> float`

- [ ] **Step 1: Write the failing tests:** "How much is owed?" finds the page that says only "borrowings"; only chosen reports are searched; a report added after the first search is found; a removed one is not; an empty index and an empty list of reports both return `[]`; asking for more passages than exist returns those there are. `overlap([1, 2, 3], [3, 1, 9])` is 2/3 and `overlap([], [])` is 1.

- [ ] **Step 2: Implement `search_meaning`.** Embed the question, ask ChromaDB for the closest passages in the chosen reports, then read their text from SQLite. Drop any that SQLite doesn't have.

- [ ] **Step 3: Run the tests, then both methods on the 50.** Embedding the question and searching should take well under the 2 seconds allowed for showing passages. If it doesn't, report which part is slow.

- [ ] **Step 4: Check ChromaDB against an exact search.** `python -m evals.exact_check` compares each of the 30 single questions with every passage in its ticked reports using NumPy, then prints the average top-3 overlap, the correct pages found by each, and typical search times. If the overlap is below 95%, set `ef_search` to 200, rebuild and run Step 3 again. Keep the figures for the write-up.

- [ ] **Step 5: Commit** "Add and measure meaning search with ChromaDB", with the scores and the overlap.

---

### Task 8: Combine them, if it helps (G03)

**Files:**
- Modify: `rag/index.py`, `evals/retrieval.py`, `tests/test_index.py`

**Interfaces:**
- Produces: `fuse(rankings: list[list[Hit]], limit: int, k: int = 60) -> list[Hit]`; `ReportIndex.search(question: str, report_ids: list[int], limit: int, method: str = DEFAULT_METHOD) -> list[Hit]`, with `method` being `keyword`, `meaning` or `both`. Stage 2 calls only `search`

- [ ] **Step 1: Write the failing tests:** a passage ranked 2nd in both lists beats one ranked 1st in only one; a passage in both appears once; `fuse([[], hits], 3)` keeps the order of `hits`; an unknown method raises `ValueError`.

- [ ] **Step 2: Implement.** A passage's score is the sum of `1 / (k + rank)` over the lists, with ranks from 1. `both` fuses the top 20 of each method. Leave `k` at 60; don't tune it.

- [ ] **Step 3: Run all three methods on the 50.**

- [ ] **Step 4: Decision.** `DEFAULT_METHOD` becomes `both` only if it finds more of the 30 single questions than the better single method. On a tie, compare the 10 comparisons; if still tied, keep the simpler one. Write the reason beside the constant.

- [ ] **Step 5: Compare with the targets:** 26 of 30, and 7 of 10. If either is missed, show the user the misses, sorted into bad text, bad split or bad ranking, before starting stage 2. Any fix is tried on the practice questions first, and the original score stays in the write-up.

- [ ] **Step 6: Commit** "Choose the search method from the results", with the table.

---

### Task 9: Copy results to Langfuse

**Files:**
- Create: `evals/langfuse_copy.py`, `.env.example`, `tests/test_langfuse_copy.py`
- Modify: `requirements.txt`, `evals/retrieval.py`, `README.md`

**Interfaces:**
- Consumes: the JSON saved by `run`
- Produces: `connect() -> Langfuse | None` (`None` without keys), `copy_run(client, results: Path, questions: list[Question]) -> None`

- [ ] **Step 1: Add** `langfuse>=5.3,<6`, install, and run `pip check`. Expected: no broken requirements. `.env.example` lists `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL=https://cloud.langfuse.com` with empty keys.

- [ ] **Step 2: Write the failing tests** with a fake client that records calls: without keys, `connect()` returns `None` and the runner exits normally; every question is saved under its own id, so running twice makes no duplicates; one experiment is made per method, with `max_concurrency=1`; the task returns the saved hits and never searches again; `found` is 1 or 0, and is left out for unanswerable questions; if the client raises an error, the runner says "Saved here, but not copied to Langfuse" and still exits with 0.

- [ ] **Step 3: Implement.** Use `create_dataset` with the name `report-assistant-v1`, `create_dataset_item` with `id`, then `get_dataset(...).run_experiment(name=..., run_name=..., task=..., evaluators=[...], max_concurrency=1)` and `flush()`. Replaying saved results keeps the local file as the only source. Put the real search seconds in as a score, because Langfuse would only time the replay.

- [ ] **Step 4: The user creates a Langfuse account and puts the keys in `.env`** themselves. Never print the keys or ask for them in chat. If the user prefers to wait, skip to Step 6; nothing else depends on this.

- [ ] **Step 5: Copy the three runs** and check in Langfuse that they appear side by side with the same `found` totals as the local table.

- [ ] **Step 6: Commit** "Copy evaluation results to Langfuse".

---

### Task 10: Write up the search results

**Files:**
- Create: `docs/report-assistant-results.md`, `evals/published/search.json`
- Modify: `README.md`

- [ ] **Step 1: Write the results page:** the before-and-after table against its targets; the ticked and `--all-reports` scores; three real misses with their causes; ChromaDB against the exact search; memory and speed. State the limits: 50 questions is a small sample, who drafted and who approved the questions, and that the search method was chosen using the same 30 questions that score it.

- [ ] **Step 2: Copy the final run** to `evals/published/search.json`, with passage text cut to 15 words. Confirm that every number on the page matches this file.

- [ ] **Step 3: Update the README:** what works so far, how to download the reports, and the single command that repeats the results.

- [ ] **Step 4: Check it from clean.** Delete `evals/workspace/index`, follow the README's own steps, and confirm the same table appears. Run the whole test suite. Expected: all pass.

- [ ] **Step 5: Commit** "Publish the search results". Show the user the table, then write the plan for stage 2.
