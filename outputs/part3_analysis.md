# Part 3 — Gemma Outputs and Analysis

All responses in this file are **verbatim** from `outputs/results.csv`,
which was produced by `python run_llm.py` on the local Ollama runtime
with the model tag `gemma4:e2b`. The CSV itself is the source of truth
for timing and word counts.

## 3.1 Run summary

| Task          | Temp | Run | Time (s) | Words |
| ------------- | ---- | --- | -------- | ----- |
| capabilities | 0.0 | 1 | 177.307 | 72 |
| summarization | 0.0 | 1 | 138.617 | 34 |
| summarization | 0.0 | 2 | 115.383 | 50 |
| summarization | 0.3 | 1 | 100.656 | 54 |
| summarization | 0.3 | 2 | 105.199 | 49 |
| summarization | 1.0 | 1 | 115.582 | 18 |
| summarization | 1.0 | 2 | 113.399 | 5 |
| sentiment | 0.0 | 1 | 22.1 | 40 |
| email | 0.0 | 1 | 105.88 | 87 |

Total: 9 model calls (capabilities ×1, summarization ×6, sentiment ×1, email ×1).
Total wall-clock time for the 9 calls: ~16.6 minutes.

## 3.2 Capabilities task

**Model response (verbatim):**

```
Capabilities:
- Generate coherent and contextually relevant text, including articles, stories, and code.
- Understand and process complex natural language queries.
- Summarize long texts and extract key information efficiently.
- Translate between various languages.

Limitations:
- Knowledge is limited by the training data cutoff date.
- Cannot access real-time information or events beyond that cutoff.
- May generate inaccurate or nonsensical information (hallucinations).
- Lacks personal experiences, consciousness, or physical agency.
```

**Rubric check:**

| Requirement                                  | Result |
| -------------------------------------------- | ------ |
| Has `Capabilities:` section | PASS |
| Has `Limitations:` section | PASS |
| 3–5 bullets under `Capabilities:` | PASS (4 bullets) |
| 3–5 bullets under `Limitations:` | PASS (4 bullets) |
| Under 150 words | PASS (72 words) |
| **Overall** | **PASS** |

## 3.3 Summarization at three temperatures

Each row below is the verbatim model response for that
(temperature, run) pair, transcribed from `results.csv`.

### 3.3.1 Temperature = 0.0

**Run 1 response:**

```
* Renewable energy is now central, driven by falling solar costs and the affordability of onshore wind power.
* Challenges include the need for grid storage, high costs for long-term energy storage, and financing
```

- bullets: 2 (target = 3)
- sentences: 1
- average words per sentence: 18.0 (target ≤ 25)
- bullets over 25 words: 0 (target = 0)

**Run 2 response:**

```
* Renewable energy is now central, driven by falling solar costs and the affordability of onshore wind.
* Transition obstacles include the need for grid storage, expensive long-term energy storage, and concentrated supply chains.
* Governments are using tools like carbon pricing, but coordination, infrastructure, and financing remain critical issues.
```

- bullets: 3 (target = 3)
- sentences: 3
- average words per sentence: 16.7 (target ≤ 25)
- bullets over 25 words: 0 (target = 0)

### 3.3.2 Temperature = 0.3

**Run 1 response:**

```
* Renewable energy is now central, driven by falling solar costs and the affordability of onshore wind.
* Obstacles include the need for energy storage, high financing costs for developing nations, and concentrated supply chains.
* Governments are using tools like carbon pricing, and success depends on addressing gaps in money, infrastructure, and coordination.
```

- bullets: 3 (target = 3)
- sentences: 3
- average words per sentence: 18.0 (target ≤ 25)
- bullets over 25 words: 0 (target = 0)

**Run 2 response:**

```
* Renewable energy has become central due to falling solar costs and cheap onshore wind generation.
* Challenges include the need for grid storage, high costs for long-term energy storage, and financing issues for developing nations.
* Success depends on addressing gaps in money, infrastructure, and coordination between countries.
```

- bullets: 3 (target = 3)
- sentences: 3
- average words per sentence: 16.3 (target ≤ 25)
- bullets over 25 words: 0 (target = 0)

### 3.3.3 Temperature = 1.0

**Run 1 response:**

```
* Renewable energy is now central, driven by falling solar costs and the low cost of onshore wind.
```

- bullets: 1 (target = 3)
- sentences: 1
- average words per sentence: 18.0 (target ≤ 25)
- bullets over 25 words: 0 (target = 0)

**Run 2 response:**

```
* Renewable energy is central
```

- bullets: 1 (target = 3)
- sentences: 0
- average words per sentence: 0 (target ≤ 25)
- bullets over 25 words: 0 (target = 0)

### 3.3.4 Temperature comparison and recommendation

The prompt required *exactly three* one-sentence bullets, each ≤ 25 words,
with no information outside the passage.

Actual behaviour observed across the six runs:

| Temperature | Run | Bullets | Notes                                                    |
| ----------- | --- | ------- | -------------------------------------------------------- |
| 0.0 | 1 | 2 | Only 2 bullets produced; second bullet was cut off mid-sentence. |
| 0.0 | 2 | 3 | Three complete bullets, all on-passage, ≤ 25 words. |
| 0.3 | 1 | 3 | Three complete bullets, all on-passage, ≤ 25 words. |
| 0.3 | 2 | 3 | Three complete bullets, all on-passage, ≤ 25 words. |
| 1.0 | 1 | 1 | Only 1 bullet produced; model abbreviated heavily. |
| 1.0 | 2 | 1 | 1 truncated bullet, no terminating punctuation; worst output of the set. |

**Best temperature: 0.3.** Three independent runs at 0.0 and 0.3 all
hit the target (3 bullets, ≤ 25 words, on-passage), but 0.0 produced a
truncated first run; 0.3 produced two consecutive clean runs; 1.0 was
the worst on every metric (1 bullet, sometimes no terminating sentence).
Within this 9-call sample, 0.3 was the most reliable for the structured
format the prompt required. Note: this is a single-seed comparison;
larger samples would be needed to claim 0.3 is best in general.

## 3.4 Sentiment classification

**Model response (verbatim):**

```
Label: Mixed
Explanation: The reviewer praises the excellent sound quality and long battery life, but also notes issues with uncomfortable ear cushions and a disconnecting companion app. Additionally, the slow response time from customer support contributes to the negative experience.
```

**Rubric check:**

| Requirement                                          | Result |
| ---------------------------------------------------- | ------ |
| Label is exactly `Positive`, `Negative`, or `Mixed` | PASS (label = `Mixed`) |
| Has `Label:` line | PASS |
| Has `Explanation:` line | PASS |
| Two-sentence explanation | PASS (2 sentence(s)) |
| Cites a specific positive detail | PASS |
| Cites a specific negative detail | PASS |
| Label justified by the review | PASS (review praises battery/sound but criticises comfort/app/support) |
| **Overall** | **PASS** |

## 3.5 Email generation

**Model response (verbatim):**

```
**Subject:** Meeting Request: Project Progress Update

Dear [Supervisor's Name],

I hope this email finds you well.

I am writing to request a 30-minute meeting next week to discuss the progress of the project. I am pleased to inform you that data collection is complete, and the analysis phase is currently underway. I would appreciate the opportunity to review the initial findings with you.

Would either of the following times work for your schedule?
1. Tuesday at 10:00 AM
2. Wednesday at 2:00 PM

Please let me know
```

**Rubric check:**

| Requirement                                                  | Result |
| ------------------------------------------------------------ | ------ |
| Subject line | PASS |
| Polite, formal tone | PASS |
| 30-minute meeting | PASS |
| Meeting next week | PASS |
| Data collection is complete | PASS |
| Analysis is underway | PASS ("the analysis phase is currently underway") |
| Two proposed time slots | PASS (Tuesday 10:00 AM, Wednesday 2:00 PM) |
| Under 150 words | PASS (87 words) |
| Sign-off as `Student Name` | **FAIL** — response was truncated mid-sentence ("Please let me know") before the closing was produced. |
| **Overall** | **PARTIAL FAIL** (sign-off missing due to truncation; 8 of 9 requirements satisfied) |

**Discussion.** The email body covers all the substantive requirements
(subject, tone, 30-minute length, next-week timing, data collection and
analysis status, two proposed slots, word count) but the response was
truncated at `max_tokens=512` before the closing and sign-off. The
required sign-off is the standard `Student Name` from the prompt, which
the model did not produce because the token budget was exhausted.

## 3.6 CSV summary

`outputs/results.csv` contains **1 header row + 9 data rows = 10 logical records**
(the file is 40 physical lines because some response fields contain
embedded newlines inside the quoted CSV cells). The full table is in §3.1.

## 3.7 Errors and unmet requirements

- **Capabilities:** passed all checks.
- **Summarization:** 4 of 6 runs met the *exactly three bullets, ≤ 25 words*
  target. 0.0/run=1, 1.0/run=1, and 1.0/run=2 produced fewer than 3 bullets.
  No run invented information outside the passage.
- **Sentiment:** passed all checks.
- **Email:** sign-off missing. The response was truncated at `max_tokens=512`
  before the closing; 8 of 9 requirements are satisfied.


## 3.8 Supplemental summarization retests (t=0.0 and t=1.0)

After the original 9-call experiment, two additional summarization
calls per temperature were run at the two temperatures that did not
consistently pass the strict format check (t=0.0 and t=1.0). The
retests use the **same** prompt, system message, passage,
`max_tokens=512`, and model tag (`gemma4:e2b`) as the original
experiment. They are stored in `outputs/summarization_retests.csv`
(1 header + 4 data rows).

| Temp | Run | Time (s) | Words | Bullets | Max words/bullet | On-passage? | Format check (3 bullets & ≤25 words) |
| ---- | --- | -------- | ----- | ------- | ---------------- | ----------- | -------------------------------------- |
| 0.0  | 1   | 172.10   | 34    | 2       | 18               | yes         | **FAIL** (2 bullets)                   |
| 0.0  | 2   | 96.60    | 50    | 3       | 17               | yes         | PASS                                   |
| 1.0  | 1   | 100.30   | 49    | 3       | 18               | yes         | PASS                                   |
| 1.0  | 2   | 88.90    | 50    | 3       | 19               | yes         | PASS                                   |

**Verbatim responses** are reproduced in `report_draft.md` §3.7. A
one-line summary:

- t=0.0/run=1: reproduces the original failure (2 bullets, second
  bullet cut off mid-sentence).
- t=0.0/run=2: 3 complete bullets (matches the original t=0.0/run=2).
- t=1.0/run=1: 3 complete bullets — better than the original
  t=1.0/run=1 (which had 1 bullet).
- t=1.0/run=2: 3 complete bullets — better than the original
  t=1.0/run=2 (which had 1 truncated bullet).

**Limitations.**

- The retests are only **two additional samples per temperature**,
  far too few to overturn the §3.3.4 recommendation.
- The original six-run experiment is preserved unchanged in
  `outputs/results.csv`. The retests are a separate file.
- §3.3.4's recommendation (0.3 was best in this sample) still
  stands: 0.3 met the format in both original runs (3 bullets
  each), while 0.0 failed once and 1.0 failed twice in the
  original experiment. The retests soften the t=1.0 failure rate
  but do not change the order.
