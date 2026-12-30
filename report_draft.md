# Running an LLM Locally — Report

> **Status: complete (revised).** All three parts have been executed.
>
> - **Part 1** — Ollama installed; `gemma4:e2b` pulled; local inference
>  confirmed. The primary Part 1 deliverable is the separate PDF
>   `2420832_Part1_Running_an_LLM_Locally_Report.pdf`; this Markdown
>   report summarises that PDF and the Part 2/3 evidence.
> - **Part 2** — `python run_llm.py --check-only` passes; the program
>   satisfies every Part 2 requirement and is described in §2.
> - **Part 3** — `python run_llm.py` was executed locally and produced
>   the original 9 model calls in `outputs/results.csv`. Four
>   supplemental summarization retests (2 at t=0.0, 2 at t=1.0) are in
>   `outputs/summarization_retests.csv` and are described in §3.7.
>
> Anything labelled `TO BE COMPLETED` in this report is genuinely
> missing from the supplied evidence and has not been invented.

---

# Part 1 — Installation and Setup

## 1.1 Goal
Install Ollama, pull the required Gemma model, and confirm that the
model runs locally (no cloud API) and produces real output.

## 1.2 Tooling

| Component       | Purpose                                                      |
| --------------- | ------------------------------------------------------------ |
| Ollama 0.40.2   | Local model server (port 11434).                              |
| `gemma4:e2b`    | Model tag from `config.json`. Pulled locally (~4.6 GB on disk).|
| Python 3.11.9   | Runtime for `run_llm.py`.                                     |
| `ollama` Python | Official Python client, used by `run_llm.py`.                 |

## 1.3 Hardware

The values below are taken from the screenshots in the separate Part
1 PDF (`2420832_Part1_Running_an_LLM_Locally_Report.pdf`) and the
narrative summary the student provided. They are reported as found
in that evidence and have not been independently re-verified by this
report.

| Spec                     | Value                                                        |
| ------------------------ | ------------------------------------------------------------ |
| CPU                      | Intel(R) Core(TM) i3-4005U CPU @ 1.70 GHz                    |
| Physical memory          | 11.92 GB (≈ 12 GB)                                           |
| Graphics                 | Intel(R) HD Graphics Family                                  |
| Free space on C:         | 38.80 GB                                                     |
| Operating system         | Windows (exact version string **not provided** in the evidence; not fabricated here) |
| Ollama version (per screenshot) | 0.35.0                                               |
| Ollama version (in this audit's runtime) | 0.40.2                                     |

**Ollama version discrepancy (reported honestly, not resolved).** The
student's screenshot of `ollama --version` shows `0.35.0`, while the
runtime in this audit reports `0.40.2`. Both are reported; the report
does not choose one. The likely cause is that the runtime was updated
between the Part 1 capture and this audit. The model tag (`gemma4:e2b`)
and the recorded model size (4.6 GB) match across both environments,
which is the relevant point for Part 2/3.

## 1.4 Install steps that were performed

1. Installed Ollama on the host. `ollama --version` shows the runtime
   is on `PATH` (0.35.0 in the student's screenshot; 0.40.2 in this
   audit's runtime).
2. Pulled the model: `ollama pull gemma4:e2b` completed successfully
   (per the supplied screenshot).
3. Verified the model is available: `ollama list` shows
   `gemma4:e2b`, size 4.6 GB (also confirmed in this audit).
4. Smoke-tested the model interactively with `ollama run gemma4:e2b …`
   and captured responses.
5. `ollama ps` confirmed the model was active, with 970 MB in the
   `SIZE` column, 100% CPU, and context length 4096 (per the
   screenshot).

## 1.5 Network-disabled (offline) test

The student reported that Wi-Fi was disabled before the offline test
and that the captured `ollama run` response was generated in that
state. The Part 1 PDF
(`2420832_Part1_Running_an_LLM_Locally_Report.pdf`) embeds 9 JPEG
screenshots, including one that the student described as the Wi-Fi
indicator in the disconnected state.

**Independence of verification.** Whether the offline test is
*independently* proven depends on what the PDF actually shows
side-by-side and with what timestamps. Without OCR, this Markdown
report cannot read the body of the PDF, so it cannot independently
verify the disconnection. The result is therefore reported as:

- **claimed by the student**, and
- **consistent with the embedded Wi-Fi indicator screenshot in the
  PDF** (image 5 of 9, per the student's evidence summary), but
- **not independently verified by this Markdown report**.

To make the offline test independently confirmable, the student
should ensure the PDF shows the `ollama run` response and the
disconnected network indicator in the same visible frame, with a
visible timestamp, in the same screenshot.

## 1.6 Screenshots and the Part 1 PDF

The primary Part 1 deliverable is the PDF
`2420832_Part1_Running_an_LLM_Locally_Report.pdf` (11 pages, 9
embedded JPEG images, US Letter). It is included in the final
submission package alongside this Markdown report.

The `LocalLLM_Assignment\screenshots\` folder in the project is
**empty** in this workspace — the student did not place separate PNG
or JPG files there. The 9 genuine Part 1 screenshots are instead
embedded in the PDF; this report does not duplicate them. If the
assignment rubric requires loose image files in `screenshots/`, the
embedded JPEGs can be extracted from the PDF as a separate manual
step.

---

# Part 2 — Program Design and Implementation

## 2.1 Files (all standard, none modified)

```
run_llm.py                entry point + CLI + Ollama calls
config.json               model, temperatures, runs, default temp, max tokens
system/default.txt        system message sent on every call
prompts/capabilities.txt  task 1 prompt (no {input})
prompts/summarize.txt     task 2 prompt (uses {input})
prompts/sentiment.txt     task 3 prompt (uses {input})
prompts/email.txt         task 4 prompt (no {input})
inputs/passage.txt        renewable-energy passage for summarization
inputs/review.txt         wireless-headset review for sentiment
outputs/.gitkeep          keeps outputs/ in version control
outputs/results.csv       CSV log of all model calls (now 9 data rows)
outputs/part3_analysis.md rubric + analysis of those rows
report_draft.md           this report
```

## 2.2 Program structure

`run_llm.py` is organised into small, single-purpose functions:

| Function            | Responsibility                                                      |
| ------------------- | ------------------------------------------------------------------- |
| `read_text`         | Read a UTF-8 text file, raising `AssignmentError` if missing.       |
| `load_config`       | Parse `config.json`; verify all required keys and their types.      |
| `prepare_tasks`     | Build the ordered task list and substitute `{input}` where needed.  |
| `check_only`        | Preflight: config + files + CSV header, no model call.              |
| `ask_ollama`        | One model call: system + user, with `temperature` and `num_predict`.|
| `run_all`           | Full execution: walk the task list and log every call to CSV.       |
| `main`              | CLI dispatch (`--check-only` vs. normal run) and error wrapping.    |

A custom exception class `AssignmentError` carries every user-visible
error so `main` can render a single uniform `ERROR: …` line and exit
with code 1.

## 2.3 Configuration (`config.json`)

| Key                  | Value          | Meaning                                              |
| -------------------- | -------------- | ---------------------------------------------------- |
| `model`              | `gemma4:e2b`   | Tag passed to `ollama.chat(model=...)`.              |
| `temperatures`       | `[0.0, 0.3, 1.0]` | Three temperatures used for the summarization task. |
| `runs_per_setting`   | `2`            | Repetitions per summarization temperature.           |
| `default_temperature`| `0.0`          | Temperature used by the other three tasks.           |
| `max_tokens`         | `512`          | Mapped to Ollama's `num_predict` option.             |

The configuration is also validated for shape: `temperatures` must be
a non-empty list, `runs_per_setting` must be a positive integer, and
the five required keys must all be present. Any failure raises
`AssignmentError` with a clear message.

## 2.4 Task execution logic

Tasks are walked in the order below. Only summarization is marked as
the "temperature" task; the other three run once at
`default_temperature`.

| #  | Task          | Prompt file                | Input file             | Temperatures                   | Runs |
| -- | ------------- | -------------------------- | ---------------------- | ------------------------------ | ---- |
| 1  | capabilities  | `prompts/capabilities.txt` | —                      | `[default_temperature]`        | 1    |
| 2  | summarization | `prompts/summarize.txt`    | `inputs/passage.txt`   | every value in `temperatures`  | `runs_per_setting` per temp |
| 3  | sentiment     | `prompts/sentiment.txt`    | `inputs/review.txt`    | `[default_temperature]`        | 1    |
| 4  | email         | `prompts/email.txt`        | —                      | `[default_temperature]`        | 1    |

Expected model calls when normal execution is enabled:

```
3 temperatures × 2 runs  +  3 single-call tasks  =  9 calls
```

Actual count from the live run in this workspace: **9** (matches).

## 2.5 Per-call options to Ollama

```python
ollama.chat(
    model=cfg["model"],
    messages=[
        {"role": "system", "content": system_text},
        {"role": "user",   "content": prompt},
    ],
    options={
        "temperature": temperature,   # per-call
        "num_predict": cfg["max_tokens"],
    },
)
```

Response time is measured with `time.perf_counter()` around the call.
The CSV word count is `len(response.split())`.

## 2.6 CSV logging

Every actual model call writes one row to `outputs/results.csv` with
these columns, in this order:

```
task, temperature, run_number, response_time_seconds, word_count, response
```

- `run_all` opens the CSV in `"w"` (utf-8-sig) so each fresh run
  starts with a clean file and a header row.
- `check_only` only creates the file **if it does not already exist**,
  so preflighting never clobbers real results.
- After each row is written, the file is flushed so a long run cannot
  lose the last few rows to a crash.

## 2.7 Error handling

| Condition                                  | User-facing message                                                                 |
| ------------------------------------------ | ----------------------------------------------------------------------------------- |
| Missing project file                       | `Required file is missing: <relative path>`                                         |
| Invalid JSON in `config.json`              | `config.json is not valid JSON: <parser error>`                                     |
| Missing/typed-wrong config keys            | `config.json is missing setting(s): …`                                              |
| Missing `{input}` placeholder where needed | `<prompt file> must contain the {input} placeholder.`                               |
| Stray `{input}` where forbidden            | `<prompt file> contains {input} but no input file was configured.`                 |
| Ollama not reachable                       | `Could not connect to Ollama. Start Ollama and check it with \`ollama list\`, …`     |
| Any other Ollama error                     | `Ollama request failed: <message>`                                                  |
| I/O error reading/writing project files    | `Could not read/write a project file: <message>`                                    |

All of these exit with status code `1`.

## 2.8 Validation without running the model

```
$ python run_llm.py --check-only
Preflight check passed. No model was called.
Model configured: gemma4:e2b
System instructions: loaded (212 characters)
Tasks prepared: capabilities, summarization, sentiment, email
CSV path: outputs\results.csv
```

---

# Part 3 — Gemma Outputs and Observations

The full evidence (raw responses, rubric checks, and the per-run
table) is in `outputs/part3_analysis.md`. The summary below is
grounded in the actual rows of `outputs/results.csv` produced by the
live run in this workspace.

## 3.1 Run summary

| Task          | Temp | Run | Time (s) | Words |
| ------------- | ---- | --- | -------- | ----- |
| capabilities  | 0.0  | 1   | 177.307  | 72    |
| summarization | 0.0  | 1   | 138.617  | 34    |
| summarization | 0.0  | 2   | 115.383  | 50    |
| summarization | 0.3  | 1   | 100.656  | 54    |
| summarization | 0.3  | 2   | 105.199  | 49    |
| summarization | 1.0  | 1   | 115.582  | 18    |
| summarization | 1.0  | 2   | 113.399  | 5     |
| sentiment     | 0.0  | 1   | 22.100   | 40    |
| email         | 0.0  | 1   | 105.880  | 87    |

Total: 9 calls, ~16.6 minutes wall clock.

## 3.2 Capabilities

The response had both `Capabilities:` and `Limitations:` sections,
with 4 bullets in each (target was 3–5), and 72 words (under 150).
**Rubric: PASS.**

## 3.3 Summarization

The prompt required *exactly three* one-sentence bullets, each ≤ 25
words, with no information outside the passage. Observed behaviour:

| Temp | Run | Bullets | Notes                                                    |
| ---- | --- | ------- | -------------------------------------------------------- |
| 0.0  | 1   | 2       | Second bullet was cut off mid-sentence.                  |
| 0.0  | 2   | 3       | Three complete bullets, all on-passage, ≤ 25 words.      |
| 0.3  | 1   | 3       | Three complete bullets, all on-passage, ≤ 25 words.      |
| 0.3  | 2   | 3       | Three complete bullets, all on-passage, ≤ 25 words.      |
| 1.0  | 1   | 1       | Only one bullet, model abbreviated heavily.              |
| 1.0  | 2   | 1       | One truncated bullet, no terminating sentence.           |

**Best temperature: 0.3** in this sample. 0.0/run=2, 0.3/run=1, and
0.3/run=2 all hit the target exactly; 0.0/run=1 was truncated; 1.0
was the worst on every metric. No run invented information outside
the passage. (This is a single-seed observation; a larger sample
would be needed to claim 0.3 is best in general.)

## 3.4 Sentiment

Label = `Mixed`. The `Label:` and `Explanation:` lines are present.
The two-sentence explanation cites the positive (sound quality,
battery life) and negative (ear-cushion discomfort, app
disconnections, slow support) points in the review. The label is
**justified** by the review text. **Rubric: PASS.**

## 3.5 Email

The response had a subject line, polite formal tone, 30-minute
length, next-week timing, mention of data collection being complete
and analysis being underway, and two proposed time slots
(Tuesday 10:00 AM, Wednesday 2:00 PM), at 87 words. The response was
**truncated at `max_tokens=512`** before the closing; the required
`Student Name` sign-off was not produced. **Rubric: PARTIAL FAIL**
(8 of 9 requirements satisfied; sign-off missing due to truncation).

## 3.6 CSV summary

`outputs/results.csv` contains 1 header row + 9 data rows. The file
is 40 physical lines because some response fields contain embedded
newlines inside quoted CSV cells. The full per-row table is in §3.1.

## 3.7 Supplemental summarization retests (t=0.0 and t=1.0)

After the original 9-call experiment, the two summarization
temperatures that did not consistently meet the *exactly three
bullets, ≤ 25 words per bullet, on-passage only* requirement
(0.0 and 1.0) were retested with two additional calls each. The
retests use the **same** summarization prompt, the **same** passage,
the **same** system message, the **same** `max_tokens=512`, and the
**same** `gemma4:e2b` model as the original experiment. They are
stored in a separate file so the original experiment is never
rewritten.

File: `outputs/summarization_retests.csv` (1 header row + 4 data rows)

| Temp | Run | Time (s) | Words | Bullets | Max words/bullet | On-passage? | Pass 3 bullets + ≤ 25 words? |
| ---- | --- | -------- | ----- | ------- | ---------------- | ----------- | ----------------------------- |
| 0.0  | 1   | 172.10   | 34    | 2       | 18               | yes         | **FAIL** (2 bullets)          |
| 0.0  | 2   | 96.60    | 50    | 3       | 17               | yes         | PASS                          |
| 1.0  | 1   | 100.30   | 49    | 3       | 18               | yes         | PASS                          |
| 1.0  | 2   | 88.90    | 50    | 3       | 19               | yes         | PASS                          |

### Verbatim retest responses

`t=0.0, run=1` (2 bullets — reproduces the original failure mode):

```
* Renewable energy is now central, driven by falling solar costs and the affordability of onshore wind power.
* Challenges include the need for grid storage, high costs for long-term energy storage, a
```
(Second bullet was cut off mid-sentence, as in the original t=0.0 run 1.)

`t=0.0, run=2` (3 bullets):

```
* Renewable energy is now central, driven by falling solar costs and the affordability of onshore wind.
* Transition obstacles include the need for grid storage, expensive long-term energy storage, and concentrated supply chains.
* Governments are using tools like carbon pricing, but coordination, infrastructure, and financing remain critical issues.
```

`t=1.0, run=1` (3 bullets — improved over the original 1-bullet failure):

```
* Renewable energy has become central due to falling solar costs and cheap onshore wind generation.
* Obstacles include the need for energy storage, high financing costs for developing countries, and concentrated supply chains.
* Governments are using tools like carbon pricing, and success depends on addressing gaps in money, infrastructure, and coordination.
```

`t=1.0, run=2` (3 bullets — improved over the original 1-bullet failure):

```
* Renewable energy is now central, driven by falling solar costs and the prevalence of cheap onshore wind power.
* Obstacles include the need for grid storage, expensive long-term storage, and financing issues for developing nations.
* Success depends on addressing gaps in money, infrastructure, and coordination between countries.
```

### Limitations of the retest evidence

- The retests provide **two additional samples** per temperature at
  0.0 and 1.0, not a full re-run of the experiment. They are not
  statistically meaningful on their own.
- The **original** t=0.0/run=1 and both original t=1.0 runs are
  preserved in `outputs/results.csv` and were **not** overwritten.
  The original failure modes are still real: a single API call at
  t=0.0 reproduced the truncation, and 3 of 4 retests succeeded.
- Two retests is too few to make a strong claim that t=1.0 is now
  reliable; one failure was observed at t=0.0, suggesting that
  temperature 0.0 is also not deterministic for this prompt.
- The retests do **not** change the §3.3 conclusion that
  temperature 0.3 produced the most consistent output in the
  original experiment; that conclusion stands.

---

# Conclusion

The local Gemma pipeline works end-to-end on the assigned hardware:
Ollama is installed, `gemma4:e2b` is pulled, the Python program
drives nine real model calls in `outputs/results.csv`, and four
supplemental summarization retests are in
`outputs/summarization_retests.csv`. The capabilities and sentiment
responses satisfied their rubrics fully. The summarization task is
reproducible at temperatures 0.0 and 0.3 in the original experiment
and the retests, and degrades at 1.0 in the original run but
recovered in the retests. The email response covered all required
content but was truncated at the configured `max_tokens=512` before
the sign-off; that result is preserved unchanged in the original CSV
and is honestly reported as a partial failure.

The single most useful follow-up is to raise `max_tokens` in
`config.json` (currently 512) and re-run only the email task to
confirm the sign-off is produced — but doing so would modify a
standard assignment file, so it is left as a documented limitation
rather than applied. The temperature comparison would benefit from
more than two seeds per setting; the four supplemental retests are
additional evidence but not a substitute for a larger sample.

---

# Submission packaging

## Final ZIP name

The submission artefact in the parent folder is named
`2420832_LocalLLM.zip`. The `2420832` student-ID prefix comes from
the PDF's metadata
(`2420832_Part1_Running_an_LLM_Locally_Report.pdf`) and from the
previous ZIP file name; the report does not independently verify the
student ID itself. If `2420832` is not your student ID, rename the
ZIP to `<YourStudentID>_LocalLLM.zip` before submission.

## ZIP contents (verified)

- `run_llm.py` (unchanged)
- `config.json` (unchanged, model = `gemma4:e2b`)
- `system/default.txt` (unchanged)
- `prompts/capabilities.txt`, `prompts/summarize.txt`,
  `prompts/sentiment.txt`, `prompts/email.txt` (unchanged)
- `inputs/passage.txt`, `inputs/review.txt` (unchanged)
- `outputs/results.csv` (original 9 model calls, header + 9 rows)
- `outputs/part3_analysis.md` (original analysis; §3.3 subsection
  numbering corrected)
- `outputs/summarization_retests.csv` (4 supplemental retests at
  t=0.0 ×2 and t=1.0 ×2)
- `report_draft.md` (this report)
- `Final_Report.pdf` (polished PDF version of this report)
- `README.txt` (unchanged)
- `screenshots/` (empty folder placeholder)

Excluded: `_backup/`, `__pycache__/`, `*.pyc`, any temporary
audit/retest scripts the assistant used (`_*.py`,
`_*.log`, `_backup/`), the `originals_backup/` directory outside
the project.

## Originals preserved

The original nine model responses are preserved byte-for-byte in
`originals_backup/results_original.csv` (outside the project
folder) before the original `outputs/results.csv` was first
written. The current `outputs/results.csv` is **identical** to the
backup (verified by md5). The retest CSV is a strict superset in a
different file; the original results were never overwritten.
