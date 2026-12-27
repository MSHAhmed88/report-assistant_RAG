# Search results

How often does the search find the right page of an annual report? This page covers stage 1 of the project, the search.
Nothing here measures written answers, which come next.

**Result:** the right page was found for **25 of 30** questions about one report, one short of the target of 26,
and for **8 of 10** comparisons, above the target of 7. The first version found 19 and 5.

## What was tested

- **Reports:** six annual reports (Form 10-K), three each from Nvidia and Microsoft. They have 769 pages, split into 2,838 passages.
- **Questions:** 50, agreed before any search code was written. 30 are about one report, 10 compare two, and 10 have no answer in the
  reports. Those last 10 are for testing refusals in stage 2, so they are not scored here.
- **Found:** one of the passages returned is from a page that answers the question. A question about one report gets
  3 passages. A comparison gets 2 from each report, and must find the right page in both.
- **Answer in the passages:** stricter. A returned passage must contain the agreed quote, because the language model will only
  see the passages and not the whole page.

Many questions avoid the report's own words on purpose: "How long does Nvidia promise to fix or replace faulty products?" rather than "warranty".

## Before and after

Only the reports a question is about are searched, as when a user ticks them on the page.

| Version | Search | Found, one report (30) | Found, comparison (10) | Answer in passages, one report (30) | Answer in passages, comparison (10) | Typical seconds |
|---|---|---|---|---|---|---|
| First version | keyword | 17 | 6 | 15 | 6 | 0.11 |
| First version | meaning | 19 | 5 | 17 | 4 | 0.04 |
| First version | both | 19 | 5 | 17 | 5 | 0.16 |
| Company name left out | keyword | 17 | 6 | 15 | 6 | 0.10 |
| Company name left out | meaning | 21 | 7 | 20 | 6 | 0.05 |
| Company name left out | both | 22 | 7 | 22 | 7 | 0.15 |
| **Re-ranker added** | **reranked** | **25** | **8** | **24** | **8** | **0.60** |
| Target | | 26 | 7 | | | 2 |

1. **First version.** Keyword search (SQLite) and meaning search (ChromaDB with bge-small embeddings), alone and combined by
   reciprocal rank fusion. Combining them found no more pages than meaning search alone.
2. **Company name left out.** When one company's reports are searched, every passage is about that company. Its name in the question only
   pulled the search towards general descriptions of the company. Leaving it out helped meaning search.
   Combining the two then found one more page than meaning search alone. That was enough to choose it under the rule set beforehand, but
   could easily be luck (4 gained, 3 lost).
3. **Re-ranker added.** A second small model (ms-marco-MiniLM-L6-v2) reads the question with each of the best 10 passages, and puts them in order.
   It found the right page for 3 more single questions and 1 more comparison, and lost none. By the stricter measure it gained the same 4 but lost 1 answer
   that the version before it had found. It takes about four times as long, but is well within the limit.

Both changes were tried on separate practice questions first. The rule for accepting the re-ranker was written down before its score on the 50 was seen.

## The questions it still misses

| Question | What went wrong |
|---|---|
| How long does Nvidia promise to fix or replace faulty products? | The answer was 12th in the combined list, and the re-ranker reads only 10. It rates that passage above the three it returned. |
| How much does Nvidia rely on its largest buyers? | The same: the answer was 11th, just outside the 10. |
| What share of Nvidia's workers left during the year? | "Share" was taken to mean company shares, so it returned pages about share buybacks. The report says "turnover rate". |
| At what time of year does Microsoft bring in the most money, and why? | It returned pages about interest payments. The report says "seasonality". |
| How long has the same accountancy firm checked Microsoft's books? | The answer is one line, "auditor since 1983", at the end of a long passage about tax. |

The two missed comparisons are also about staff turnover and auditors.

**One answer the re-ranker lost:** which products were caught by the export rules of October 2023. The search before it had the list of products in 2nd place.
The re-ranker moved three passages about the same rules above it, so the right page was found but the list itself was left out.

Reading 12 passages would probably fix the first two in the table. That hasn't been done, because changing the search to suit these 50 questions would make the
score meaningless. On the practice questions, reading 20 did no better than 10 and took about twice as long.

## Searching every report at once

| Version | Search | Found, one report (30) | Found, comparison (10) | Answer in passages, one report (30) | Answer in passages, comparison (10) | Typical seconds |
|---|---|---|---|---|---|---|
| Every report searched | keyword | 11 | 4 | 8 | 4 | 0.14 |
| Every report searched | meaning | 13 | 3 | 11 | 3 | 0.07 |
| Every report searched | both | 16 | 3 | 12 | 3 | 0.20 |
| Every report searched | reranked | 16 | 3 | 14 | 3 | 0.68 |

Don't read the difference as the benefit of ticking reports. Companies repeat many facts every year, and the same answer in another
year's report counts as wrong here. It does show why the app will ask which reports to search.

## Is ChromaDB's fast search missing anything?

No. ChromaDB looks at only some of the passages, so its top 3 was compared with an exact search of every passage for the 30 questions.
They agreed completely (100%) and found the same 21 pages.

At this size the exact search is also quicker: 0.2 ms against 12.1 ms, once the embeddings are in memory. ChromaDB is used because it
stores the embeddings and can filter by report, and because it would keep its speed with far more reports. Six reports don't need it for speed.

## Speed and memory

Measured on a desktop PC with an Intel i5-8400T, 8 GB of memory and no graphics card. Ubuntu runs under Windows and gets 3 GB.

| With the language model (Qwen3.5-2B) loaded but not answering | |
|---|---|
| Search of one report, typical | 0.63 seconds |
| Comparison of two reports, typical | 1.31 seconds |
| Memory used by the search, with both small models | 489 MB, 587 MB at most |
| Lowest free memory | 1,859 MB, or about 630 MB if the language model's own file is counted as used |
| Adding all six reports | 5 to 10 minutes |

## Limits of these results

- **Small sample.** With 30 questions, a gain of two or three could be luck. Going from both searches to the re-ranker found the page for 4 more of the 40 questions
  and lost none, which would happen by chance about 1 time in 8 (sign test, p = 0.12). By answers in the passages it was 4 gained and 1 lost, which could easily be
  chance (p = 0.38). The whole change from keyword search, 10 pages gained and none lost, is much clearer (p = 0.002).
- **Slightly optimistic.** The search method was chosen by its score on the same questions that are reported here. A new set might score lower.
- **The test questions had some influence.** The idea of leaving out the company's name came from a review that looked at misses among the 50 as well as the practice
  questions. Six of the 23 practice questions that have an answer share its passage with a test question, though they ask different things.
- **Who wrote the questions.** An AI assistant (Claude) drafted them with the correct pages, and the project's author agreed them. A program checks that each
  quote really is on its page. One was corrected after the first scores: its quotes were made stricter, and its question and pages stayed the same.
- **Two companies.** Both are large American technology companies that write in a similar way. Other reports may be harder.
- **Timing.** Speed and memory beside the language model were measured once, on the 25 practice questions, while it was idle. The script isn't in the repo yet.

## Check it yourself

The results behind each table are in [`evals/published/`](../evals/published), with the pages found for every question.
The questions, correct pages and quotes are in [`evals/retrieval.toml`](../evals/retrieval.toml). The [README](../README.md) has the steps to run it again.

| File | What it holds |
|---|---|
| `search.json` | The final version, with all four searches |
| `search-1-first-version.json`, `search-2-name-left-out.json` | The earlier versions |
| `search-every-report.json` | The final version, searching every report |
| `exact-check.json` | ChromaDB against the exact search |

Each file records the models, library versions and a fingerprint of the code. The way the code is fingerprinted changed after the two earlier versions, so
only the files from the final version can be matched to the code they were published with.
