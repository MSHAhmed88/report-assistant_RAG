# Report Assistant

Ask questions about company annual reports, and get answers with the exact page as evidence, or "The reports don't say".
It runs on an ordinary 8 GB PC with no graphics card.

![Report Assistant comparing two Microsoft reports. The answer cites page 9 of each, and the passages it was given are listed below](docs/images/page.png)

Each yellow number opens the PDF at the page it came from. You can add your own reports, ask about one, or compare two.

## Results

**Answers**, marked by a person. The 25 new questions are the fairer test, because they were first used once this version was finished:

| Measure | Target | 50 questions | 25 new questions |
|---|---|---|---|
| Correct answers | 70% | 21 of 40 (53%) | 13 of 20 (65%) |
| Refused, though the reports have the answer | at most 10% | 14 of 40 (35%) | 5 of 20 (25%) |
| Refused, when the reports don't have the answer | 90% | 10 of 10 | 4 of 5 (80%) |
| The cited passage supports the answer | 80% | 21 of 26 (81%) | 15 of 16 (94%) |

Its answers are usually backed by the page they cite, but it still refuses too many questions that it could answer. It is weakest at comparing two reports:
3 of 10 were correct on the 50 questions, and 3 of 6 on the new ones.

**Search**, on the same 50 questions (10 of them have no answer, so they are not counted here):

| Search | Right page, one report (of 30) | Right page, comparing two (of 10) |
|---|---|---|
| Keyword search | 17 | 6 |
| Meaning search | 19 | 5 |
| Both, with the company's name left out | 22 | 7 |
| **With a re-ranker** | **25** | **8** |
| Target | 26 | 7 |

On the page, the passages usually appear in 1 to 2 seconds. The first word of an answer usually takes 20 to 35 seconds for one report and 30 to 45 for two. [The full results](docs/report-assistant-results.md) explain
each step, the causes of the misses and the limits of a test this small.

## How it works

```
ADDING A REPORT
PDF -> text with page numbers -> short passages that never cross a page -> SQLite (words) and ChromaDB (embeddings)

ASKING A QUESTION
Question -> keyword search + meaning search -> combined by rank -> best 10 read again by the re-ranker -> best 3
         -> Qwen writes an answer, or refuses -> after a refusal, a second look -> ordinary code checks the citations
```

| Part | Made with |
|---|---|
| Keyword search, and the record of reports | SQLite FTS5 |
| Embeddings and meaning search | ChromaDB, with bge-small-en-v1.5 embeddings |
| Re-ranker | ms-marco-MiniLM-L6-v2 |
| Running both of those models | ONNX Runtime, on the processor |
| Written answers | Qwen3.5-2B (Q4_K_M), with llama.cpp |
| The page | Gradio, inside a FastAPI app that also serves the PDFs |
| Comparing test runs, and following an answer back to its cause | Langfuse (optional) |

## Try it

You need Linux, or Ubuntu under Windows (WSL), with Python 3.12, about 4 GB of disk space, and about 2.5 GB of free memory.

1. Get the code and install it:

   ```bash
   sudo apt update && sudo apt install -y git curl python3-venv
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

3. Install [llama.cpp](https://github.com/ggml-org/llama.cpp), which runs the language model. The results here were made with commit `4b98ab805`:

   ```bash
   sudo apt install -y build-essential cmake libssl-dev
   git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
   git -C ~/llama.cpp checkout 4b98ab805
   cmake -S ~/llama.cpp -B ~/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF
   cmake --build ~/llama.cpp/build --target llama-server -j 2
   ```

4. Download Qwen (about 1.3 GB). When it says that it is listening, press Ctrl+C:

   ```bash
   ~/llama.cpp/build/bin/llama-server --no-mmproj -hf "unsloth/Qwen3.5-2B-GGUF:Q4_K_M" --port 8081 -c 2048 --cache-ram 0
   ```

5. Start Report Assistant, then open <http://localhost:7861>:

   ```bash
   bash scripts/start_app.sh
   ```

   Open "Add a report", choose a PDF, and type the company and year. 130 pages take a little over a minute. The reports used here are
   linked in [`evals/reports.toml`](evals/reports.toml). Reports that are only pictures of text can't be searched.

To close it, press Ctrl+C in the terminal.

**Your data.** Only this PC can open the page. Your reports and a record of your questions are kept in `~/report-assistant-data`. Removing a report on the page also deletes
the saved questions about it. To delete everything, close the app and delete that folder. If you use Langfuse, delete the copies there too.

## Repeat the results

The tests use their own index, separate from the page's. First make a folder for the six reports:

```bash
mkdir -p evals/workspace/documents
```

Download them in a browser, from the links in [`evals/reports.toml`](evals/reports.toml). Microsoft's site refuses download tools.
Save each one there under its id, for example `nvidia-2026.pdf`. Each file is checked, so you will be told if any are missing or different.

Then build the index, which took 5 to 10 minutes on the PC used here, and run the search test, which takes a few minutes:

```bash
~/report-env/bin/python -m evals.build_index
bash scripts/run_retrieval_eval.sh
```

This asks Qwen the 50 questions, which takes about 25 minutes. Then you mark the answers yourself:

```bash
bash scripts/run_answers_eval.sh --split test
bash scripts/mark_answers.sh evals/results/answers-test-DATE.json
```

You can also ask these six reports a question from the command line:

```bash
bash scripts/ask.sh "How many programmers use Nvidia's software tools?" nvidia-2025
bash scripts/ask.sh "How did gaming revenue change?" nvidia-2025 nvidia-2026
bash scripts/ask.sh --list
```

To run the code's own tests, use `~/report-env/bin/python -m pytest`. They don't need the reports or Qwen.

## Langfuse (optional)

Every test run, and a record of every question you ask, is saved on your PC. To compare runs side by side and see each step of an answer in
[Langfuse](https://langfuse.com), copy `.env.example` to `.env` and fill in your project's two keys. Choose keys with full access, or removing a report
can't delete its copies there, and the page will say so. Your questions, the passages found and the answers
are then sent to Langfuse as well. So are the results of each search test, with the agreed pages and short quotes. Answers you have marked are only sent
if you run `~/report-env/bin/python -m evals.langfuse_copy FILE`. Without keys nothing is sent, and everything else works the same.

**Two versions side by side.** These are averages over the answers given: "correct" went from 0.75 (18 of 24 answers) to 0.81 (21 of 26). Counted over all 40 questions
that have an answer, that is 45% and 53%.

![Langfuse comparing the first version with the final one on the same 50 questions](docs/images/langfuse-runs.png)

**A wrong refusal, followed to its cause.** Asked what could happen if Nvidia's suppliers can't make enough chips, the app said "The reports don't say". The trace shows why:
the search brought a passage about suppliers and data security, so Qwen never saw pages 15 and 18, which have the answer.

![Langfuse showing the passages that Qwen was given for this question](docs/images/langfuse-trace.png)

**A wrong figure that no check caught.** Asked on the page how Azure's revenue growth changed, the app said it went from 21% in 2025 to 41% in 2026. The 41% is right, but Azure grew 34% in 2025.
The search had found the right passage. It says that Intelligent Cloud, the division Azure belongs to, grew 21%, and two sentences later that Azure grew 34%. Qwen took the wrong one.
The app checks that every figure is somewhere in the passages, and 21% is, so it gave no warning. Opening the cited page shows the mistake, which is why every answer links to its page.

## More

- [Results of the answers and the search](docs/report-assistant-results.md)
- [What it will do, and why](docs/brief.md)
- [Design](docs/superpowers/specs/2026-12-27-report-assistant-design.md)
- Build plans: [the search](docs/superpowers/plans/2026-12-27-report-assistant-1-search.md), [the answers](docs/superpowers/plans/2026-12-27-report-assistant-2-answers.md) and [the page](docs/superpowers/plans/2026-12-29-report-assistant-3-page.md)
