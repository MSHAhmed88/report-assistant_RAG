# Report Assistant, stage 3: the page - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a page in the browser where the user adds their own annual reports, asks a question about one or compares two, and opens the PDF at the cited page.

**Architecture:** `rag/app.py` holds the page's behaviour with no Gradio in it, on top of stage 2's `Assistant`. `rag/page.py` lays it out in Gradio, and `rag/server.py` runs it inside a FastAPI
app that also serves the PDFs. One script starts Qwen and the page together.

**Tech Stack:** stages 1 and 2, plus Gradio 6 (which brings FastAPI and uvicorn), pytest.

**Spec:** `../specs/2026-12-27-report-assistant-design.md`, and the brief `../../brief.md` (tasks I01-I03 and J03)

## What a trial showed

Throwaway code, 29 December 2026, with Gradio borrowed from the chatbot's environment. Nothing was installed.

| Question | Result |
|---|---|
| Does everything fit in memory? | Yes. The app used about 530 MB and Qwen 1.4 GB, with 1.9 GB of Ubuntu's 2.9 GB still available |
| Does a citation open the right page? | Yes. A link ending `#page=38` opened Nvidia's 2025 report at page 38 |
| Can Qwen be stopped while it reads? | Yes, but the next question then waited 23 seconds. Reading in batches of 128 tokens (`-b 128`) cut that to 4, and reading was no slower |
| Can another website use the page? | A request that named another website was accepted, so a check is needed |
| Would fixing the two faults in the second look change a published answer? | It shouldn't: none of the 33 second looks or the refusals contains the words involved. Task 1 checks this properly |

## Changes to agree

1. **One question at a time, not a chat.** Each question is answered on its own, as in the tests. Qwen has no room for earlier answers as well as the passages, so a chat would suggest a memory that it
   doesn't have. A new question replaces the last one on the screen.
2. **One report, or two to compare.** The design let the user tick any number, but only one and two were tested.
3. **Three small changes to tested code,** each shown not to change the published answers: a quote can't lose its "not" before "Mr." or "Dr.", "U.S." in a refusal doesn't stop the second look, and
   `-b 128`. If `-b 128` changes any answer in the check, it is left out.
4. **Removing a report also deletes its copies in Langfuse.** This needs a new Langfuse key with Full access, which the user makes and puts in `.env`. With the present key the page says that copies remain.
5. **The user records the two-minute demo,** from a script written in Task 6. It should be in their own words, because it is for employers. The README also gets a screenshot.

## The page

```
┌ Reports ───────────────┐   What would you like to know?
│ Tick one, or two to    │  ┌──────────────────────────────────────────────┐
│ compare                │  │ How did gaming revenue change?         [Ask] │
│ [x] Nvidia 2025        │  └──────────────────────────────────────────────┘
│ [x] Nvidia 2026        │   Searched: Nvidia 2025 and Nvidia 2026
│ [ ] Microsoft 2025     │
│                        │   Gaming revenue was up 9% in 2025 [1] and 41% in 2026 [3].
│ > Add a report         │   Evidence: [1] Nvidia 2025, page 38   [3] Nvidia 2026, page 37
│ > Remove a report      │
│                        │   Passages found
│ Qwen connected         │   [1] Nvidia 2025, page 38   "Gaming revenue for fiscal..."  > Show all
│                        │   > How this answer was found
└────────────────────────┘   Copies go to Langfuse. Qwen makes mistakes, so check the page it cites.
```

- The passages appear first. Until the first word, the answer's place says that Qwen is reading, and that it usually takes about 25 seconds, or 30 to 35 for two reports.
- Every citation is a link that opens the PDF at that page in a new tab.
- "How this answer was found" shows the passages with their scores, which ones Qwen was given, who refused and why, the second look, and the time each step took.
- The looks follow the chatbot: the same colours, fonts, light and dark, and rounded question box.

## Global Constraints

- Work on the branch `page`. Commit after each task. Push only when the user asks.
- Don't change anything in `../Local_ai`. Its code may be read and copied.
- Run from the repo root in Ubuntu-24.04 with `~/report-env/bin/python`.
- Outside Task 1, `rag/answer.py`, `rag/second_look.py`, `shared/` and the prompt stay as they are. The only change to the search code is one new method that reads a page count.
- The page listens on 127.0.0.1 only, port 7861, because the chatbot uses 7860. A PDF is chosen by its report's id, never by a file path. There is no public question-answering API.
- The app's reports are kept in `~/report-assistant-data`, apart from the test index in `evals/workspace`. On the Windows drive, saving held up other work for 4 to 11 seconds.
- Memory: the app stays under 700 MB with Qwen loaded.
- Passages appear within 2 seconds, and the first word within 35 seconds, or 45 for a comparison.
- Tests need no internet, no model and no Langfuse account. Checks that need Qwen are run by hand, and stop only the Qwen they started.
- Never print the Langfuse keys, or ask for them in chat.
- Errors a user could see are plain English. Comments explain why.

## Review Focus

Each of these has a test in the task named.

1. A report's text or a company's name contains HTML or Markdown. It is shown as ordinary text and never run (Task 3).
2. Another website open in the same browser sends a request to the page, or reaches it under another host name. Both are refused (Task 4).
3. One of two ticked reports was removed in another tab. The page says so, and doesn't answer from the one that is left (Task 2).
4. Stop is pressed before the first word, part way through, or during the second look, and another question is asked at once (Task 2).
5. The same company and year is added again, or as "nvidia" instead of "Nvidia". The first is refused, and the second takes the saved spelling (Task 2).
6. The app is started twice. The second copy stops before it touches the databases (Task 4).

## Files

| File | Job |
|---|---|
| `rag/app.py` | What the page can do: list, add, remove, ask, stop. No Gradio, so it can be tested without a browser |
| `rag/show.py` | Turns answers, passages and the trace into safe HTML |
| `rag/page.py`, `rag/style.css` | The Gradio layout, and its looks |
| `rag/server.py` | FastAPI: the page, the PDFs, the safety checks, starting and closing |
| `scripts/start_app.sh` | Starts Qwen if it isn't running, then the page |

---

### Task 1: Two faults in the second look, and a faster stop

**Files:** Modify `rag/second_look.py`, `rag/answer.py`, `scripts/start_qwen.sh`, `docs/report-assistant-results.md`. Test `tests/test_answer.py`

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("title", ["Mr.", "Mrs.", "Ms.", "Dr."])
def test_a_quote_keeps_the_not_before_a_title(title):
    passage = f"The board did not ask {title} Smith to stay as chairman for another year."
    assert sentence_in(passage, "Smith to stay as chairman for another year") == passage

def test_an_abbreviation_is_not_a_second_sentence():
    assert not _says_more("The reports don't say how many U.S. staff there are.")
    assert not _says_more("The reports don't say how many U.K. staff there are.")
    assert _says_more("The reports don't say how many work in the U.S. The total is on page 4.")
```

- [ ] **Step 2: Run them.** `~/report-env/bin/python -m pytest tests/test_answer.py -k "title or abbreviation"`. Expected: every title case and the abbreviation test fail on their assertions.
- [ ] **Step 3: Implement** by adding the titles to `SENTENCE_END`, and in `_says_more` by counting "U.S. " or "U.K. " as an end only before a word that starts a new sentence: The, This, These, It, They, In or However.
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Step 5: Replay every saved second look** (33 published, and those in the saved practice runs) through the old and new code, and every saved refusal through `_says_more`. Expected: no differences.
  If there is one, stop and tell the user before going on.
- [ ] **Step 6: Add `-b 128`** to `scripts/start_qwen.sh`, with a comment saying that it lets Stop take effect sooner. Ask 20 practice questions, chosen by position before looking, first without it and then
  with it, and save both runs. No saved practice run used the final code, so the first run is needed too. Expected: the same words in all 20. If any differs, take `-b 128` out again and record that a question after Stop may wait about 25 seconds.
- [ ] **Step 7: Add a short note** to the results page: what changed after the tests, and how it was shown that no published answer changes. Commit.

### Task 2: What the page can do

**Files:** Create `rag/app.py`, `tests/test_app.py`. Modify `rag/keywords.py`

**Interfaces:**
- Consumes: `Assistant.ask/remove/tidy_up`, `ReportIndex.add/reports/pdf_path`, `LLMClient`, `Traces`
- Produces:
  - `class StoppableClient(LLMClient)` with `stop() -> None` and `restart() -> None`. It overrides `_connect`, keeps the open response, and `stop` calls `response.raw.shutdown()`. Any error that follows is
    raised as `Stopped(LLMError)`, with the text `You stopped this answer.`
  - `@dataclass(frozen=True) View(searched: list[Report], sources: list[Source], text: str, answer: Answer | None, notice: str, busy: bool)`
  - `class ReportApp(index: ReportIndex, client: StoppableClient, traces: Traces)` with `reports() -> list[Report]`, `add(pdf: Path, company: str, year: str) -> str`, `remove(report_id: int) -> None`,
    `ask(question: str, report_ids: list[int]) -> Iterator[View]`, `stop() -> None`, `status() -> str`, `tidy_up() -> None`, `close() -> None`
  - `PassageStore.pages_with_text(report_id: int) -> int`

- [ ] **Step 1: Write the failing tests for adding and removing.** Names and what each asserts:
  - `test_adding_needs_a_company_and_a_sensible_year`: company `"  "` gives `Type the company's name.`; years `""`, `"soon"`, `"1899"` and two years from now give `Type the report's year, such as 2026.`; nothing is saved
  - `test_the_same_company_and_year_is_refused`: `Nvidia 2026 is already here. Remove it first if you want to replace it.`
  - `test_a_known_company_keeps_its_spelling`: adding `" nvidia "` after `Nvidia` saves `Nvidia`
  - `test_pages_without_text_are_mentioned`: `Added Acme 2025: 4 pages. 1 of them has no text that can be searched.`
  - `test_a_refused_pdf_says_why`: a scanned PDF raises `ReportError` with stage 1's message
  - `test_removing_returns_before_langfuse_answers`: with a Langfuse stand-in that blocks, the report leaves `reports()` within 2 seconds, and its message appears in `status()` once it answers
  - `test_a_failed_removal_is_shown`: an `OSError` while removing appears in `status()` in plain English
- [ ] **Step 2: Write the failing tests for asking**, using `FakeQwen`:
  - `test_passages_come_before_the_answer`: the first view has sources, no text and `busy`; the last has the checked `Answer` and is not busy
  - `test_only_one_or_two_reports`: none gives `Tick a report first.`; three give `Tick one report, or two to compare them.`
  - `test_a_ticked_report_that_was_removed_is_noticed`: `One of the reports you ticked has been removed. Please choose again.`, and Qwen gets no request
  - `test_passages_stay_when_qwen_is_not_running`: the last view has the sources and stage 2's message, and isn't busy
  - `test_stop` in three cases: before the first word (within 2 seconds, passages kept, notice `Stopped.`), part way (the text so far, marked as unfinished) and during the second look (the refusal stands)
  - `test_a_question_after_stop_is_answered_normally`
  - `test_stop_as_the_reply_ends_does_nothing`: `shutdown` raises `ValueError` or `RuntimeError` once a reply has ended, and neither may reach the user
- [ ] **Step 3: Run them.** Expected: they fail because `rag.app` doesn't exist.
- [ ] **Step 4: Implement.** `ask` calls `client.restart()` first and turns `ReportError` and `LLMError` into a notice. `remove` and `tidy_up` do the Langfuse part in a background thread and keep its message
  for `status()`, which also says whether Qwen is connected.
- [ ] **Step 5: Run the whole suite, then commit.**

### Task 3: The page

**Files:** Create `rag/show.py`, `rag/page.py`, `rag/style.css`, `tests/test_show.py`, `tests/test_page.py`. Modify `requirements.txt` (`gradio>=6.34,<7`)

**Interfaces:**
- Consumes: `ReportApp`, `View`
- Produces: `show.answer(view: View) -> str`, `show.passages(sources: list[Source]) -> str`, `show.trace(answer: Answer) -> str`, `show.link(source: Source) -> str`; `page.build_page(app: ReportApp, copies_sent: bool) -> gr.Blocks`; `page.LOOKS: dict`

- [ ] **Step 1: Install Gradio** in `~/report-env`, then check that the versions listed by `evals/build_index.py` haven't changed, so the test index isn't built again.
- [ ] **Step 2: Write the failing tests for `show`:**
  - `test_text_from_a_report_is_never_run`: `<script>`, `<img onerror=…>`, `[x](javascript:…)` and `**` in a passage, an answer and a company's name come out escaped
  - `test_a_citation_opens_its_page`: `[1]` becomes a link to `/reports/3.pdf#page=38` with `target="_blank"` and `rel="noopener"`; `[1, 2]` gives two links; `[9]`, which wasn't given, stays plain
  - `test_the_printed_page_number_is_shown_when_it_differs`: `page 38 (printed 36)`
  - `test_the_trace_says_who_refused`, for `search`, `topic` and `qwen`, and lists scores, passages left out, the second look and seconds
  - `test_the_answer_warns_about` an unfinished answer, figures not found, and passages there was no room for
- [ ] **Step 3: Run them, then implement `show`** with `html.escape` on every value. Expected: they fail for the missing module, then pass.
- [ ] **Step 4: Write the failing tests for the page:** no event is open to API callers; Ask and Stop swap while busy; Add clears its fields only when it worked; removing asks for confirmation and names the report;
  the footer mentions Langfuse only when copies are sent.
- [ ] **Step 5: Implement `build_page`.** Asking, adding and removing share one lane, so they take turns. Stop is outside it. The passages are drawn once and then skipped, or an opened passage would close with
  every new word. A timer refreshes the status every 10 seconds. An uploaded file is deleted after it is added or refused.
- [ ] **Step 6: Run the whole suite, then commit.**

### Task 4: The server and one start command

**Files:** Create `rag/server.py`, `scripts/start_app.sh`, `tests/test_server.py`. Modify `tests/test_scripts.py`

**Interfaces:**
- Produces: `build_server(app: ReportApp, copies_sent: bool) -> FastAPI`, `lock(folder: Path) -> IO`, `main() -> None`

- [ ] **Step 1: Write the failing tests**, with FastAPI's `TestClient`:
  - `test_a_report_opens_in_the_browser`: `/reports/1.pdf` gives 200, `application/pdf` and `inline`
  - `test_only_saved_reports_are_served`: an unknown id, a removed report and `/reports/..%2Findex%2Freports.db` give 404 or 422, and never a file
  - `test_other_host_names_are_refused`: `Host: evil.example` gives 400
  - `test_other_websites_are_refused`: a POST to the page's queue and to its upload address with `Origin: https://evil.example` gives 403; `http://localhost:7861` and no origin are allowed
  - `test_the_app_runs_once_per_folder`: a second `lock` raises `Report Assistant is already running. Open http://localhost:7861`
  - `test_closing_sends_what_is_waiting`: Langfuse's `flush` is called when the server closes
  - in `test_scripts.py`: `start_app.sh` starts Qwen only if needed, stops only the Qwen it started, and shows the address
- [ ] **Step 2: Run them, then implement.** Expected: they fail for the missing module, then pass. `main` takes the lock before it opens the index, sets Gradio's upload folder inside the data folder and empties it,
  starts `tidy_up` in the background, and explains a taken port in plain English.
- [ ] **Step 3: Run the whole suite, commit, then have a fresh reviewer check Tasks 1 to 4.** Fix what matters, and give the user a short summary.

### Task 5: Try it for real

- [ ] **Step 1: Start the app** with `bash scripts/start_app.sh` and add the six reports through the page. Record how long each takes.
- [ ] **Step 2: Measure** on 10 of Task 1's 20 practice questions, at least 3 of them comparisons: time until the passages, time until the first word, and the most memory used. Compare with the limits above.
- [ ] **Step 3: Check that the page answers as the tests did:** the same 10 answers, word for word, as in Task 1's saved run. The 10 are among those 20.
- [ ] **Step 4: Use the page in a browser,** light and dark, wide and phone width: a citation opens its page; a refusal; a comparison; Stop, then another question; Qwen switched off; a scanned PDF; a report removed
  while another tab has it ticked. Every fault found gets a failing test first.
- [ ] **Step 5: Test deletion in Langfuse,** if the user has made the Full access key: ask one question about a small made-up report, remove the report, and check that its copy has gone. Then delete the one leftover trial
  trace. Without the key, check that the page says copies remain.
- [ ] **Step 6: The user tries it,** with their own question and a report of their choice. Commit.

### Task 6: Demo, README and final review

- [ ] **Step 1: Update the README:** a screenshot of the page near the top, `start_app.sh` as the main way to use it, where reports are kept and how to delete everything. Update the brief and design where the page differs.
- [ ] **Step 2: Write the demo script** for the user: under two minutes, with an answer and its cited page, a comparison, a refusal, and one honest sentence about the results. Waiting may be cut, if the video says so.
- [ ] **Step 3: Check a fresh copy:** follow the README from clone to a first answer on the page, then remove the copy.
- [ ] **Step 4: Final review by a fresh reviewer** of everything since `main`. Fix what matters, run the whole suite, and search the changes for personal details.
- [ ] **Step 5: Stop and show the user.** Publish only on their yes.

## Not in this stage

Chat history, voice, more than two reports at once, scanned reports, and better answers. Company names that are ordinary words, such as Next, are still left out of the search. "Mr." and "Dr." are handled, but other
rare abbreviations could still cut a quote short.
