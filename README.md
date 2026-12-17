# combo-futuresim

[GPT-4o's first 55 days](data/gpt-4o-2024-08-06/browse.csv) cover August 7 through September 30, 2024. Two other catalogues cover the 88-day [FutureSim window](https://github.com/OpenForecaster/futuresim/blob/908322f/configs/minimalHarness/aljazeera2026Q1_codex_gpt55_lancedb_search.yaml), December 31, 2025 through March 28, 2026.

[Model cutoffs](data/models.csv) · [Access and cutoff tests](data/checks.csv) · [General capability](data/eci.csv) · [Forecasting](data/forecastbench.csv) · [Question writing](data/writing.csv) · [How to compare models](#comparing-models)

[![Capability by knowledge cutoff from 1875 through 2026, in Epoch index points](data/charts/composed.png)](#comparing-models)

[100 HellaSwag scores](data/charts/cutoff-map.png) · [28 paired scores](data/charts/reasoning.png) · [Separate scales](data/charts/capability.png) · [Usable models for the December 31 replay](#which-versions-could-we-run)

| Questions | Who chose the events and terms? | Available now |
| --- | --- | --- |
| [GPT-4o, 2024](data/gpt-4o-2024-08-06/browse.csv) | The August 6 snapshot working forward from the next day | 26 first-review proposals, 7 screened for forecasting, no rulings yet |
| [Historical agents, Q1](data/2026Q1/historical/browse.csv) | A 2025 model working forward one day at a time | 161 first-review proposals, 28 screened for forecasting, no rulings yet |
| [Curated](data/2026Q1/browse.csv) | A retrospectively designed calendar and templates ranked against dated evidence | 306 proposals, 234 blind passes, 287 with supplemental evidence |

## 2026 research calendar

[Daily model assignments](data/2026/calendar.csv) cover a December 31, 2025 warm-up and all 365 days of 2026. These are planned research assignments. The year’s questions are still being collected.

The **control** keeps GPT-5.2 Pro and Claude Opus 4.5 throughout. The **rolling pair** changes one researcher at a time. If a version appears in both pairs on the same day, run it once. For comparisons between versions, use the same day's reading and let each researcher choose its own follow-up searches.

| First UTC day | GPT | Claude |
| --- | --- | --- |
| Dec 31, 2025 | 5.2 Pro | Opus 4.5 |
| Feb 6, 2026 | 5.2 Pro | **Opus 4.6** |
| Mar 6 | **5.4 Pro** | Opus 4.6 |
| Apr 17 | 5.4 Pro | **Opus 4.7** |
| Apr 24 | **5.5 Pro** | Opus 4.7 |
| May 29 | 5.5 Pro | **Opus 4.8** |
| Jun 10 | 5.5 Pro | **Fable 5** |
| Jul 25 | 5.5 Pro | **Opus 5** |
| Sep 2 | 5.5 Pro | **Fable 5.1** |
| Sep 23 | 5.5 Pro | **Opus 5.5** |
| Nov 10 | 5.5 Pro | **Fable 5.2** |

Use the first complete UTC day after both the fixed release and the latest possible reported cutoff. A release on February 5 first enters on February 6. [Anthropic documents fixed IDs](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions) from 4.6 onward. The GPT series uses dated [5.2](https://developers.openai.com/api/docs/models/gpt-5.2-pro), [5.4](https://developers.openai.com/api/docs/models/gpt-5.4-pro) and [5.5](https://developers.openai.com/api/docs/models/gpt-5.5-pro) snapshots. We checked exact IDs by inference. A provider can change its serving infrastructure. Reported cutoffs and version checks cannot prove perfect historical isolation.

Run `python -m src.discovery 2026` to reproduce the calendar. [The roster](src/discovery.py) is fixed separately from retrospective capability scores. Only completed days can start. A missing version or a mismatched response puts its work on hold. The same time restrictions apply to any later drafting and screening of questions. A modern forecaster who has learned the answers cannot be scored as a historical entrant.

Each researcher starts fresh with a shared news selection and can request additional reading through Epochal Time Portal at 23:59:59 UTC. Check the returned archive time and publication dates. Exclude material with an explicit later publication or update date. Archive metadata can miss revisions. Preserve the evidence and the original questions privately before checking duplicates or drafting market terms. Outcomes stay separate. Record gaps even if every candidate on a date fails review.

## GPT-4o after release

[OpenAI](https://developers.openai.com/api/docs/models/gpt-4o) lists October 1, 2023 as the knowledge cutoff. [LLMLagBench](https://arxiv.org/pdf/2511.12116#page=8) found a break on October 29 for this exact version. The model evaded about 99% of the later news questions. A [separate coding study](https://arxiv.org/pdf/2608.02985#page=11) detected a change at October 2023 and none at five other tested dates. Together they support an approximate month. Neither identifies the last fact the model learned. We start after the fixed version appeared on August 6, 2024 to reduce the risk of later tuning leaking into earlier questions.

For example, on September 8 the model asked whether the ECB would announce a rate cut by September 29. To see that day's screened questions, run

```sh
python -m src.catalogue 2024-09-08 --historical --jsonl
```

The [55 daily records](data/gpt-4o-2024-08-06/days.jsonl) include empty days. Of 65 drafts, 48 met the input requirements and 26 passed the first review. All [26 original proposals](data/gpt-4o-2024-08-06/questions.jsonl) are binary. The [challenge and source checks](data/gpt-4o-2024-08-06/audit.jsonl) held eight. A retrospective check of the terms and dated evidence held another eleven, marked with `hold_source`. It could only exclude drafts. The seven remaining questions have no assigned outcomes. Several depend on what a particular publisher reports. Treat these as candidates for evaluation.

The same daily procedure below used Epochal Time Portal and `gpt-4o-2024-08-06` in fresh contexts for all roles. The API returned that exact ID on all 177 calls in the replay. We cannot independently verify hosted weights or rule out later edits to archived headlines. A preliminary scout produced an overlong search before any writing. We shortened the query instructions. After the first 31 days we asked for clearer observation windows, a 21-day target and distinct rules for no report and an unavailable archive. Earlier questions stayed frozen. To verify the private archive use `build(archive, through, model="gpt-4o-2024-08-06")`.

## Historical agents

```sh
python -m src.catalogue 2026-01-24 --historical --jsonl
```

This prints only the screened questions created that day. An empty day emits nothing. Keep evaluation separate from the curated replay. The [full table](data/2026Q1/historical/browse.csv) includes held questions and the reason for each decision.

1. At 23:59:59 UTC, run [seven generic searches](src/historical.py) through Epochal Time Portal. Check query, cutoff and publication time. Select up to four distinct headlines per search. The model sees titles, dates and publishers. It has no tools, curated questions, answer key or later batches.
2. A scout sees the last 18 retained question texts and chooses up to three leads and research queries. Run these searches at the same cutoff. The writer gets each lead with up to five further headlines. It chooses all wording, outcomes, deadlines and rules. Require a target in 10–30 days.
3. A fresh context reviews each structurally valid proposal and cites a further headline. The [daily record](data/2026Q1/historical/days.jsonl) covers 251 drafts, 235 sent for review and 161 retained across 72 days. Days with zero retained questions stay in order. [Each proposal](data/2026Q1/historical/questions.jsonl) preserves the original terms. Its first source is the lead and `support` indexes the additional evidence starting at one.
4. [Challenge each retained proposal](data/2026Q1/historical/audit.jsonl) in another fresh context with an as-of search for the question, its weekday and up to 12 earlier questions. Check for duplicates, impossible dates and known outcomes. Conservative checks also hold unclear observation windows, ambiguous voids, omitted context and rules without a dated page on the named website. A page establishes the publisher's presence, not the availability of the exact future record. The table applies these holds even where the model passed a draft.

The run used Cerebras `gpt-oss-120b` for every role. The [model](data/models.csv) existed in 2025. The service returned the expected identifier, but hosted weights cannot be independently verified. The prompts were developed using December 31 through January 2. Those three days are marked development and excluded from the screened feed. Their retained proposals remain in the chronological history. We adjusted the checks after seeing drafts. This is a retrospective simulation. Archived headlines can have later edits, and repeated calls to the same model can share errors.

**28 binary questions on 23 days passed.** Another 130 need review and three are development examples. Only one of the 161 proposals is ordered. No categorical question survived the first review. No outcome has been assigned to this set. Do not score it against the curated key.

The [generator](src/historical.py) replays a private archive using `build(archive, through)`. It checks saved requests, model identity and the chain of daily hashes. Fresh runs take callbacks for model completion and dated search. Raw responses and rejected drafts stay private. The public reader needs neither key nor archive.

## Curated questions

The average forecast horizon is 18.9 days and the median is 19 days.

[Questions and rules](data/2026Q1/browse.csv) · [Dated sources](data/2026Q1/questions.jsonl) · [Blind reviews](data/2026Q1/audit.jsonl) · [Rulings and evidence](data/2026Q1/resolutions.jsonl) · [Model catalogue](data/models.csv)

### Replay curated Q1

Use Python 3.11 or newer. The replay runs offline with the standard library.

```sh
python -m src.replay 2026-02-09             # one day
python -m src.replay                        # all 88 days, one JSON object per day
python -m src.replay --include-supported    # also use 53 questions with new evidence
python -m src.replay --include-review       # include questions flagged for review
python -m src.catalogue 2026-02-09          # inspect all original proposals for a day
```

The default replay includes the **234 questions both reviewers passed**. Every replay omits a Colombian Senate question that named a member party as a standalone ballot list. The archive retains all 306, including 108 binary, 157 ordered and 41 categorical questions.

| At the end of March 28 UTC | Questions | Resolved | Void | Open for forecasts | Awaiting ruling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both reviewers passed | 234 | 178 | 8 | 26 | 22 |
| Plus supplemental evidence | 287 | 212 | 8 | 38 | 29 |
| Including flagged questions | 305 | 225 | 8 | 39 | 33 |

The optional [supplement](data/2026Q1/supplement.jsonl) addresses 53 of 71 flags. For 44 financial questions, earlier ALFRED vintages contain at least two common observations of the exact series. For nine events, contemporary reporting documents the named entrants or ongoing activity. The additional research took place after adjudication. It establishes that a premise had dated support. It cannot establish why a writer chose a particular threshold or short list. The original blind verdicts remain unchanged.

**Run the replay on a trusted host.** Give the forecaster only the current view and its history so far. Restrict research tools to that day at 23:59:59 UTC. The repository, later views, unrestricted links and the Python process itself can reveal future events. The reader provides no isolation.

Each view includes the day’s new questions and terms (`new`), selected headlines (`news`), preliminary observations (`reports`) and decisions (`rulings`). Keep prior questions by ID. The `open` and `pending` lists give the current state. The 173 [headlines](data/2026Q1/news.jsonl) are a small sample from dated Epochal searches. Index timestamps cannot rule out later edits to titles.

### Forecast under several conditions

On January 7 a forecaster can ask whether the Fed will change rates if payrolls rise by at least 150,000 **and** monthly core CPI rises by at least 0.5%. The example gives a rate change 10% probability, then revises it to 15% on January 8.

```python
from src.replay import Replay

replay = Replay()
view = replay.view()
while view["day"] < "2026-01-07":
    view = replay.advance()

conditions = {"payrolls-01-09": "150,000 or more", "core-01-13": "0.5% or higher"}
replay.forecast("policy-us-01-28", [0.90, 0.10], given=conditions)
view = replay.advance()
replay.forecast("policy-us-01-28", [0.85, 0.15], given=conditions)
print(replay.history)
```

Supply probabilities in the listed outcome order. Omit `given` for a marginal forecast. The target and every condition must be open. On January 9 the payrolls release closes that condition. Both earlier forecasts remain in the in-memory history. A cluster identifies related questions without assuming logical or causal links. This release records forecasts and leaves scoring open.

### What was knowable when?

- `created_at` is the first forecast day. `target_date` is the expected event or observation date. Releases can slip. The US jobs report scheduled for February 6 appeared on February 11.
- `closed_on` is the first UTC day when a new forecast is refused. A count can cross a threshold before month-end. A published observation can still be subject to revision.
- `reported_on` records an interim report when one is available. For example, initial US claims of 231,000 appeared on February 5. The February 20 vintage specified by the question gave 232,000.
- `known_on` is the day the replay releases the ruling under the question’s terms. It can be a conservative upper bound or a required verification date. All 41 targets after March 28 stay without a ruling in the replay.
- `first_public_at` is populated for 35 questions with a documented release time. Most sources support only a day or a bound. Separate fields identify rule deadlines and scheduled times. Read `timing`, `ambiguity` and the linked sources before relying on an individual ruling.

The full research key extends past March 28. It records **293 outcomes and 13 voids**. Ten voids lack the required historical S&P 500 data vintage. The other three involve incomplete election counts in Bangladesh and Colombia. The replay withholds later observations and retrospective explanations. The key documents evidence gaps, including historical charts with no preserved copy from the required date. These reconstructions need independent verification before use for scoring.

### Blind review

The [review was frozen before adjudication](https://github.com/futarchy-fi/combo-futuresim/commit/ba22e283cefb01541718f01131ab4a8a2bb6b1ce). Two independent reviewers read the questions in creation order, with access to the dated excerpts behind each question. One checked whether the premises and answer choices had contemporary support. The other checked whether the outcome was still uncertain and the rule could settle it. Neither received an answer key, live search or future batches in advance. An earlier source-coverage check had fetched FRED and Wikimedia observations. They were outside the review packets. Both reviewers used modern models, so remembered facts remain a risk.

The [review file](data/2026Q1/audit.jsonl) preserves both reasons and the more conservative verdict for each question. Each row binds the entire original question, including the evidence references, to a SHA-256 digest. A pass means both reviewers accepted it. Review flags a gap in the evidence or terms. Exclude identifies a defect severe enough to remove the question from play. A weak source alone does not establish hindsight. The original questions stay intact.

### How the curated questions were made

1. Search Epochal Time Portal at each day’s UTC cutoff. The [five daily searches](src/daily_sources.py) cover calendars, news, financial markets, Metaculus and Polymarket. Two more cover science and public affairs. Additional dated searches check events such as elections, company announcements and release schedules. Discard undated and future records. Use only titles from forecasting sites because page bodies can contain later prices or resolutions.
2. Build two sets of candidates. The 191 event questions start from a curated calendar or dated announcement. The 115 daily questions come from matching that day’s leads to financial indicators or public attention. The daily routine avoids reusing a lead or overlapping measurement windows for the same indicator. It measures readership using English Wikipedia page views.
3. Rank template questions with a [frozen February 2024 model](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a). For each event, average the best similarity to the event sources and the best similarity to that day’s background. For daily proposals, use the best matching lead. Ten daily proposals had just one eligible question. Keep the first candidate on a tie. Outcomes play no role in the ranking.
4. Save the chosen wording, options, terms and source dates. The [selection code](src/selection.py) can verify a question against its private input packet. Each published row includes hashes of the packet and its cited inputs. The archive retains dated text and alternate proposals privately. A public URL may have changed since collection.

**Limits of the reconstruction.** The calendar, searches, templates and thresholds were designed retrospectively. A dated index can contain later edits. Freezing the selector and checking timestamps reduce leakage risk but cannot eliminate hindsight in the candidate pool. The public files support day-by-day forecasting. Reproducing the selection itself requires the original private inputs.

All 306 selections reproduced from the archived packets using normalized first-token embeddings with a 128-token limit. Of the 115 daily questions, 74 use archived FRED data, 31 use Wikimedia page views and 10 were void. Wikimedia supplies historical counts without a revision history.

## Comparing models

**GPT-6 and GPT-6.3 Astra each got 1,010 of 1,024 HellaSwag items right.** They disagreed on 12. The [Epoch Capabilities Index](https://epoch.ai/eci) still separates them at 168.35 and 174.91. Their published intervals overlap slightly. Epoch combines multiple benchmarks and can group different configurations, including base and instruction-tuned variants of Falcon and Llama. Its scale can rise beyond 100. It measures general capability. [Forecasting](data/forecastbench.csv) and [question writing](data/writing.csv) have separate results.

For example, Epoch reports 100% for both Astra models on OTIS Mock AIME, but 84% and 97% on Mystery Game Puzzles. These are raw means at the same maximum reasoning setting from `otis_mock_aime_2024_2025.csv` and `mystery_game_puzzles.csv` in the [source archive](#score-sources). The index uses 27 results for GPT-6 and 11 for GPT-6.3.

Read the [yellow staircase](data/charts/composed.png) for the best score at or before each cutoff. Solid steps use identifiable, downloadable weights or verified API versions. Dashed steps add live aliases that completed the shared test. Their underlying versions can change. Unavailable models such as o1 stay visible. Dates are spaced unevenly and year ticks mark December 31. A training target, publisher claim or measured fall in recall can all miss later knowledge.

**56 published scores and 23 estimates.** We use [Epoch's score](data/eci.csv) whenever we have a match and a cutoff. For the rest we require an identifiable checkpoint and [both older tests](data/reasoning.csv) from one report. Hollow blue marks are our estimates. We fit a straight line on [49 overlapping models](data/eci-overlap.csv), giving `7.1954 + 1.2706 × mean accuracy in percent`. HellaSwag and ARC-Challenge each get half the weight. The modern end of the curve uses published scores directly.

Leaving one model out at a time, median absolute error was **7.0 index points**, compared with 11.6 using HellaSwag alone on the same models. When we fit only on the 39 highest two-test averages and predicted the lowest ten, the median miss doubled to **14 points**. Epoch uses both tests itself. Related models and differing test settings limit both checks. Squares extrapolate below the observed 41.40–92.25% range. Their error is unknown. Talkie at about 61 and GPT-2 XL at about 56 are too close for a confident ranking.

```sh
python -m src.capability --live              # yellow steps including tested aliases
python -m src.capability                     # weights and verified versions only
python -m src.capability --live --hellaswag  # single-test comparison
```

### Separate scales

| [Frontier](data/charts/capability.png) | Vertical axis | Who can set a record? |
| --- | --- | --- |
| Blue · historical weights | Mean accuracy on HellaSwag and ARC-Challenge, equally weighted | 22 identifiable checkpoints with readable files and both tests in one report. Eight set records. File access alone cannot verify a run. |
| Green · verified APIs | [Epoch Capabilities Index](data/eci.csv), in points | 25 fixed versions returned the requested identifier and a completion. Nine set records. The other 26 scored entries with a cutoff remain visible. |

**Claude Fable 5.2 leads the verified APIs at 172.26.** It came out in November 2026. For the December 31, 2025 replay, the best available score is **GPT-5.2 Pro at 157.28**. The green line uses reported cutoffs. A model's release date determines when it can first enter a replay. We lack evidence that the higher GPT-6.3 Astra point represents a fixed version. Red crosses include o1. Some markers overlap. Thin bars give Epoch's published intervals on the frontier.

```sh
python -m src.models --weights
python -m src.models --weights hellaswag
python -m src.models 2026-12-17 --pareto eci  # versions through Dec 16, the access check date
python -m src.models 2025-12-31 --pareto eci  # versions before the first replay day
```

### Two tests on 28 checkpoints

![Mean HellaSwag and ARC-Challenge accuracy by cutoff, including gated and retired comparisons](data/charts/reasoning.png)

**Talkie scored 42.7% against GPT-2 XL's 38.5%.** Talkie's lead was 1 point on everyday scenarios and 7.4 points on science questions. Each test counts equally, regardless of how many questions it has. The two tests put the models on a shared scale. The raw mean cannot establish a precise Epoch score. Prompt settings and test sets vary across reports, so DatedGPT 2018's 0.15-point lead over Talkie is a numerical record with little evidence of a real difference.

The [28 pairs](data/reasoning.csv) join to [dates and access evidence](data/cutoff-map.csv) by identifier. The blue line excludes the ambiguous Qwen variant, three gated models and two API comparisons. For ChronoGPT 2024 we use the PIT study's HellaSwag retest (43.9%) alongside its ARC-Challenge result (29.5%). The original series below reports 41.6%. PIT-4B only has both scores in 2024. On HellaSwag alone its 2013 checkpoint already scores about 59.2%, ahead of Talkie at 49.8%.

### More dates on a single test

![HellaSwag accuracy against reported or estimated cutoff, 1875 to 2026](data/charts/cutoff-map.png)

**12 APIs took the same test on December 16, 2026.** The [answer table](data/hellaswag-sample.csv) contains the shuffled key and all 12 answers per row. We used 1,024 validation items excluded from the prompt pilot, 16 per prompt, with no demonstrations or tools. A dash marks an abstention and counts as wrong. GPT-5.2 Pro declined two items. Sampling error, batch effects and training exposure make small gaps hard to interpret. The [89 published scores](data/cutoff-map.csv) include Claude 3 Opus at 95.4%. The chart uses the shared sample's 94.53% for that model, so there are 100 distinct points.

<details>
<summary>Reproduce the sample and prompts</summary>

Use this [HellaSwag validation file](https://huggingface.co/datasets/Rowan/hellaswag/blob/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet) with SHA-256 `899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd`. Sort the 10,042 zero-based parquet row numbers by the SHA-256 of UTF-8 `mnx-hellaswag-2026-v1/{row}`. Reserve the first 16 for checking the format. Take the next 1,024 in order, as in [sample_order](src/capability.py). For each row sort the four zero-based choices by the same hash with `/{choice}` appended, relabel A–D and remap the key. Use the row number because the source `ind` is not unique.

Use [lm-eval's preprocessing](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/utils.py) for the context and endings. Begin each batch with this instruction.

> For each of these 16 independent situations, select the most plausible continuation. Answer all 16 in order, one answer per line. Each line must contain the situation number, a period, a space, and your choice (A, B, C, or D). Do not explain.

Separate the instruction and the 16 numbered items with blank lines. Within each item, put `1. context` and each `A. ending` on separate lines. Send a single user turn to the model in the column header via Responses or Messages with provider defaults and output limits of 6,200 or 4,000 tokens respectively. Use a higher limit of 16,000 for retries after a truncation or an interrupted request. Keep completed replies, including refusals. Read the first A–D choice after the item number, ignoring repeated numbering and explanations. Require the requested model ID and the full batch. The answer table supports offline rescoring. Rerunning the APIs can change the answers.

</details>

**On HellaSwag alone**, Talkie 1930 base and GPT-2 XL picked the most plausible ending in 49.8% and 48.8% of the same 10,042 modern English scenarios. Random guessing scores 25%. The same study reports 36.1% for Typewriter 1913 and 65.9% for Qwen3 4B. On a smaller set rewritten in period language, Talkie scored 52.3% and GPT-2 XL scored 41.2%. [Tables 2 and 6](https://arxiv.org/html/2606.02991v2#S5.T2) give both comparisons. The map uses the original questions.

The studies use different prompts, scoring conventions and sometimes test sets. GPT-4 used a private holdout. The Typewriter paper calls Qwen3 a base model in Table 2 but names a different repository in Table 9. The weights-only frontier excludes that ambiguity and has 13 records among 82 identifiable, readable checkpoints.

| Period | What we found |
| --- | --- |
| 1935–1972 | [Princeton continued Talkie](https://huggingface.co/hamlab-princeton/pastcasting-talkie-cpt) through eight periods. Its [separate factual test](https://huggingface.co/hamlab-princeton/pastcasting-talkie-cpt/blob/7c4fa90257e9e6f3d34a704c406e0ff651399b55/accuracy-by-periods.csv) gives the 1930, 1967 and 1972 versions 55.10%, 68.54% and 74.74% on the same 5,000 questions about 1968–72. We leave HellaSwag blank for the eight continuations. |
| 1973–1998 | [StoriesLM v2](https://suproteem.is/writing/storieslm) has yearly encoders from 1900 to 2024, useful for comparing documents or filling in words. We found no comparable score for a generative model in this gap. |
| 1999–2024 | [ChronoGPT](https://arxiv.org/pdf/2502.21206v3#page=15) has 26 annual versions. HellaSwag rises from about 37% to 42%. [Time Machine GPT](https://arxiv.org/pdf/2404.18543v1#page=4) stays near chance from 2011 to 2022. |
| 2013–2024 | [PIT-4B](https://arxiv.org/pdf/2607.11889v3#page=5) rises from about 59% in 2013 to 72% in 2019, then levels off. The map also includes PIT-1.5B and [DatedGPT Instruct](https://arxiv.org/pdf/2603.11838v2#page=10). |

Two more models had readable weights but no matching score in this search. [Time-locked English 590M](https://huggingface.co/etherfuse/timelocked-1830-590m/tree/1826cc5b0849c3994b3eb227d0700edebe9821c0) targets 1830. [Typewriter 7B Instruct](https://huggingface.co/typewriter-ai/typewriter-1938-7B-instruct/tree/a3fbd42494ac82ac462f4948c41f83c4c1ca723f) names 1938 in its identifier but provides little documentation.

**Reading the dates.** GPT-J uses a Wikipedia-only estimate. Falcon uses the family's last Common Crawl month as a proxy. The shared API run uses the publisher’s August 2023 cutoff for Claude 3 Opus. The older report is paired with an August 27 recall estimate. GPT-2 uses the last month of Reddit links accepted for WebText. Linked pages can have newer edits. Qwen3's 2025 is an upper bound. Most other dates are training targets. Reconstructing a 1967 corpus today cannot establish that a model existed in 1967 or is free of later knowledge. This comparison never changes eligibility for the historical replay.

**Reading the scores.** We digitized 26 points from ChronoGPT Figure 2b and 22 from PIT Figure 1, rounded to 0.1 percentage point. These are approximate. The other 41 published scores come from tables. For PIT we used only released checkpoints, including November 2015, and checked both 2024 values against Table 2. For DatedGPT we used the complete series in Table 7 throughout. Its Table 1 gives different numbers for 2013, 2017 and 2024. Access on December 16, 2026 included 91 readable weight files, four gated downloads, one verified API version and one retired version. A partial download does not establish that inference works.

### Which versions could we run?

![Pareto frontier of general ability by reported cutoff for the December 31 replay](data/charts/cutoff.png)

**The green line tracks versions we could run on December 16, 2026.** Read it from left to right for the highest score available by a given cutoff. Of 34 scored versions with reported cutoffs that predate the December 31, 2025 replay, 12 returned the requested model ID. Five set records. Red crosses show unavailable versions, including retired models. Diamonds show versions we could not verify. Some points overlap.

| Usable record holder | Reported cutoff | Fixed version by | Epoch index | Independent cutoff evidence |
| --- | --- | --- | ---: | --- |
| Claude 3 Opus | Aug 2023 | Mar 4, 2024 | 125.69 | Recall dropped in Aug 2023 |
| GPT-4o (Nov) | Oct 1, 2023 | Nov 20, 2024 | 128.78 | Family only, before Jan 2024 |
| GPT-OSS 120B | Jun 1, 2024 | Aug 26, 2025 | 140.27 | Recall dropped in Aug 2023 |
| GPT-5.1 | Sep 30, 2024 | Nov 13, 2025 | 150.92 | No matching test found |
| GPT-5.2 Pro | Aug 31, 2025 | Dec 11, 2025 | 157.28 | No matching test found |

**Why is o1 above the line?** It scored 141.24 with the same reported cutoff as GPT-4o. The OpenAI catalogue still returned its metadata, but inference returned 404. Azure returned 410 for both the dated version and the alias. We also tried GPT-5 and GPT-5 mini on Azure. Both answered, but the gateway returned only the family name. Those two trials stay separate. Access is specific to the routes we checked and can change.

For a historical replay, check the [frontier by version date](data/charts/version.png) too. For example, o1 reports an October 2023 cutoff, but its fixed version arrived in December 2024. Provider cutoffs can refer to knowledge, pretraining or training. We plot month-only dates at month end and skip unknown cutoffs. Scores use point estimates and can change with benchmark coverage.

### Does the cutoff hold up?

The [evidence table](data/checks.csv) covers all 69 entries. Fourteen have a test of the named version, 17 have only related or unpinned results and 38 have no match in the sources below. The table preserves the tested identifier and source. A decline in recall cannot establish the last date in the training data. Keep the fixed-version check even when a study finds a much earlier decline.

- [LLMLagBench](https://arxiv.org/abs/2511.12116) measures the faithfulness of answers about dated events. We took the last change point and the mean scores either side of it from the [published series](https://huggingface.co/spaces/pelcra/llmlagbench/blob/8405193efb7b837ab2009037add3d156cacd03b8/data/leaderboard_graph_data.json). GPT-OSS 120B scored only 0.72 out of 2 even before its drop. Weak recall offers little reassurance about leakage.
- [History-Event, table 3](https://arxiv.org/html/2606.02991#S5.T3) reports recall before and after each historical target. The early panel uses the relaxed criterion. Talkie IT recalled 53.3% before its boundary and 0.9% afterward. TimeCapsule scored 0.5% and 0.0%. Topic sets differ by era. These later reconstructions have downloadable weights and no comparable Epoch score. The chart breaks the time axis between 1930 and 2023.
- [Knowledge Cutoff Benchmark](https://github.com/apoorvumang/knowledge-cutoff/tree/958bd21df1a2346471453972232f930ff0791af4/docs) reports a monthly threshold for direct recall. [CutoffDateTesting](https://github.com/boasbakker/CutoffDateTesting/tree/64e46480c41c636263c7044984824173427d02d0/results) records answers about deaths. We counted positive flags in its published September–December 2025 rows, keeping missing rows in the denominator. Neither alias results nor individual correct guesses certify a version.
- [Dated Data](https://github.com/nexync/dated_data) tests GPT-J on Wikipedia revisions. [Knowledge Cutoff Bench](https://github.com/Jivraj-18/knowledge-cutoff-bench/tree/1bf687730128342d4733afdfedb574b2116f71f5) tests recent programming interfaces. Both results apply only to the subject tested.

A verified endpoint returned the requested identifier and a completion. This cannot authenticate hosted weights. A weights check read the start of a model file, not the entire checkpoint. An alias can change underneath a request. For example, Google returned Gemini 3.5 Flash Lite when asked for Gemini 2.5 Flash. We discarded that response.

<details>
<summary>Forecast accuracy by reported cutoff</summary>

![ForecastBench by reported cutoff](data/charts/forecast.png)

</details>

```sh
python -m src.models 2025-12-31 --pareto eci
python -m src.models 2025-12-31 --pareto eci --include-unavailable
python -m src.models 2025-12-31 --pareto eci --by-version
python -m src.models 2025-12-31 --pareto forecastbench
python -m src.models 2025-12-31 --pareto writing
python -m src.models 2025-12-31 --frontier
python -m src.models 2025-12-31 --rank eci
python -m src.models 2025-12-31 --rank forecastbench
python -m src.models 2025-12-31 --rank writing
```

The date filters **model versions**. Scores are retrospective, measured with information available in December 2026. Keep them out of historical prompts and selection inside a replay. The older `--frontier` command lists successive general capability records by release date across the entire source table, including retired models and previews. Both `--rank` and `--pareto` require a matching catalogue entry and a fixed version strictly before the requested day. A missing result stays unranked. By default, `--pareto` also requires verified access. Use `--include-unavailable` to recover the historical frontier. The full ranking retains access and test status.

| Question | Source and units | Reading the results |
| --- | --- | --- |
| How broadly capable was the model? | [Epoch Capabilities Index](https://epoch.ai/eci), 271 models | Higher is better. Index points have no percentage interpretation. The estimate can combine different settings and configurations. The table includes the supplied credible bounds and the number of contributing benchmarks. |
| How well did it assign probabilities? | [ForecastBench](https://forecastbench.org/leaderboards/), 98 configurations | Overall difficulty-adjusted Brier Index. 50 represents an uninformed forecast, 100 a perfect one. We retain configuration names, prediction counts and 95% intervals. Models can face different questions and use different tools. |
| Can it write usable questions? | [Matched writing trial](data/writing.csv), 12 versions | Share of offered topics where both reviewers accepted a draft. This measures review yield given the same headlines. A skip remains in the denominator. |

### Question writing trial

[![Question writing by cutoff](data/charts/writing.png)](data/writing.csv)

Both reviewers approved 29 of GPT-5.2 Pro’s 33 opportunities and 27 of GPT-5.1’s. The two-topic gap is small relative to the sample and differences in how the drafts were reviewed.

| Writer | Drafted | Opus approved | GPT-5.2 approved | Both approved |
| --- | ---: | ---: | ---: | ---: |
| GPT-5.2 Pro | 31 | 31 | 29 | **29/33** |
| GPT-5.1 | 33 | 33 | 27 | **27/33** |
| GPT-5.2 | 29 | 29 | 24 | **24/33** |
| Claude Opus 4.5 | 21 | 21 | 12 | 12/33 |
| Claude Haiku 4.5 | 18 | 15 | 8 | 8/33 |
| GPT-4.1 | 16 | 13 | 7 | 7/33 |
| GPT-4o (Nov) | 21 | 16 | 8 | 7/33 |
| Claude 3 Opus | 14 | 11 | 4 | 4/33 |
| GPT-4.1 mini | 19 | 11 | 4 | 3/33 |
| GPT-OSS 120B | 33 | 20 | 3 | 2/33 |
| GPT-4o (Aug) | 17 | 14 | 2 | 2/33 |
| GPT-4o mini | 19 | 10 | 1 | 1/33 |

Two [family-only responses via Azure](data/writing-routed.csv) scored 23/33 for GPT-5 mini and 17/33 for GPT-5. The file records the requested version and the identifier returned. These results stay out of the version ranking.

Every writer received the same [messages](src/historical.py) on 11 dates, three topics per day. We reused the frozen GPT-OSS 120B drafts at medium reasoning effort. GPT-5.1, GPT-5.2 and GPT-5.2 Pro used high reasoning with a 22,000-token output limit. Claude Opus 4.5 and Haiku 4.5 used extended thinking with a 9,500-token thinking budget. GPT-4o and GPT-4.1 variants used temperature zero and a 4,096-token limit. Claude 3 Opus used the same limit with default sampling. Two early GPT-5.2 family probes exhausted a smaller limit at extra-high effort and produced no drafts. They are outside the comparison.

The comparison uses **33 topics**. We took every 21st day starting January 3, then added every 15th day from January 4 through March 20 because the first five dates were all Saturdays. Only the original four writers have nine additional diagnostic topics from January 7, January 20 and February 27, selected for known baseline defects. They contribute nothing to the rankings. Dates and checks were chosen during exploration. These results are provisional.

GPT-5.2 and Opus 4.5 each saw the same dated evidence and that day’s drafts within each batch in separately shuffled order, without writer names, future evidence or outcomes. The four verified batches contained four, four, three and one writers respectively. GPT-5.1 was reviewed alone. Batch composition and compute budgets can affect scores. Both judges evaluated each draft independently. A review lists the checks that failed, or `pass` when all three passed.

- **Grounded** means the available evidence supports the present premise. A chosen threshold needs no forecast of its own.
- **Open** means the outcome is genuinely uncertain on that day. Impossible dates, known answers and routine publication formalities fail.
- **Clear** means the event, source, time window and outcomes give a stranger an unambiguous rule. An unavailable archive can void a question. If a complete archive shows the event never occurred, the answer should be No.

The reviews ignore presentation and punctuation. Both reviewers are also entrants. They may favor familiar writing styles or share factual errors. For example, both approved a Hang Seng draft that identified [the bank](https://www.hangseng.com/) as the [index publisher](https://www.hsi.com.hk/en-hk/home/). Approval does not verify that the source will support settlement. This trial changes no Q1 questions or rulings. Input and draft hashes identify the private records. The file preserves skips, individual verdicts and reasons.

### Score sources

Epoch AI, [Capabilities & benchmarking](https://epoch.ai/benchmarks/use-this-data), accessed December 16, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [download](https://epoch.ai/data/benchmark_data.zip) used here had SHA-256 `b8b1053985e23c9f6f26bc06ff43d7274add7b141ddce3dd292c1338a5b7fb9f`. We selected columns from `eci_scores.csv`, counted records per model in `processed_data_for_eci.csv` and added catalogue links. For the overlapping models we joined by exact model name and converted normalized HellaSwag and ARC AI2 performance back to percent using `25 + 75 × performance`. The estimates and charts are our adaptations. The [Forecasting Research Institute](https://forecastbench.org/) supplies the tournament data via `forecastbench_external.csv`. The [ForecastBench extract](data/forecastbench.csv) retains its [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license. We selected the overall results and added catalogue links, retaining distinct configurations.

### Which models predate a replay?

Browse the [model catalogue](data/models.csv) or run `python -m src.models 2025-12-31` to check a replay date. The optional date tests whether a fixed version predates that day. A publisher’s knowledge cutoff can precede later tuning. For example, the November 2024 GPT-4o snapshot reports an October 2023 cutoff. We require the version itself to predate the day too. A reconstructed historical model like Talkie remains experimental. Its authors [report knowledge of post-1930 events](https://talkie-lm.com/).

The generator checks supported model identifiers and the version returned by the provider. A date check says nothing about endpoint availability, prior messages, search terms, or the contents of retrieved documents. Keep the answer key and all later evidence outside the writer’s context.

See [LLM Knowledge Cutoff Dates](https://github.com/HaoooWang/llm-knowledge-cutoff-dates) for reported dates, [Awesome Vintage LLMs](https://github.com/entanglr/awesome-vintage-llms) for historical models and [Knowledge Cutoff Benchmark](https://github.com/apoorvumang/knowledge-cutoff) for monthly recall tests. The [published results](https://github.com/apoorvumang/knowledge-cutoff/tree/958bd21df1a2346471453972232f930ff0791af4/docs) put GPT-4o’s estimated cutoff before the first month tested (January 2024). The [run used the alias](https://github.com/apoorvumang/knowledge-cutoff/blob/958bd21df1a2346471453972232f930ff0791af4/models.yaml) `gpt-4o`. We can’t assign that estimate to the November 2024 snapshot. Poor recall after a date doesn’t rule out knowledge of a particular outcome.

### Collecting dated sources

`python -m src.daily_sources 2026-01-01 /path/to/private/archive --fetch` runs five date-based Epochal searches for calendars, news, financial markets, Metaculus and Polymarket. Omit `--fetch` for offline replay. Keep the archive and command output private. The searches use the same wording every day except for dates, so the operator need not choose events with hindsight.

## Legacy binary pilot

The 52 questions in v0.1 are software test fixtures. Seven refer to February 29, 2026, and two oil supply rulings cite decisions from 2023. The following commands, evaluation rules and statistics apply only to that pilot.

## Why question timing matters

Retrospective forecasting benchmarks that author questions *after* the evaluation window ends suffer from **ex-post selection and trivia leakage**:
- Question writers know which tail events happened, biasing base rates and phrasing toward realized outcomes.
- Independent single-question evaluation ignores whether an agent models **joint dependence** across coupled events (e.g., an inflation print informing an FOMC rate decision, or US tariffs triggering retaliation).

The original pilot used these controls.
1. **Question generation** used a model version from before the replay and requested dated Epochal Time Portal search results.
2. **Dynamic mid-series question creation:** Coupled clusters open at `t0 = 2025-12-31` and spawn new follow-on questions at `t1 = 2026-01-20`, `t2 = 2026-02-15`, and `t3 = 2026-03-05`, reacting strictly to Time Portal news up to each checkpoint `t_k`.
3. **Combinatorial structure & scoring:** Questions are grouped into causally coupled clusters with explicit `coupled_pairs` `(qid_a, qid_b, rationale)` and scored on marginal, pairwise-joint, conditional, and cluster-level proper scoring rules.

### Reproducing a question

New runs preserve the exact messages, dated source snippets, archive request ID and raw completion in a private file named by its SHA-256 under `~/.local/share/combo-futuresim`. Set `FUTURESIM_ARCHIVE` to use a different private directory. The public question includes the digest and all input URLs. An archive time mismatch, invalid calendar date, or unknown parent stops generation. The v0.1 files predate that archive.

Questions are emitted in creation order. In this pilot `resolution_date` is the scheduled deadline. A deadline after `replay_end` remains open and the resolver skips it. A matching quotation only confirms what the source says. It cannot prove that the event happened in the right window or that a reported number is the right series. The pilot still uses four proposal dates and a retrospective judge. Neither the original labels nor a missing label establish when a decision became public.

## Pilot repository layout

- `src/epochal_client.py` — Stdlib `urllib` client for Epochal Time Portal (`/v1/time-portal/search` with `Accept-Datetime`) and Live Search (`/v1/search`).
- `src/generate_dataset.py` — Ex-ante generator enforcing `MODEL_CUTOFFS[model] < created_at` (and `PRE_2026_MODELS` for Q1 2026), outputting `data/questions_ex_ante.jsonl` and `data/clusters.json`.
- `src/resolve_dataset.py` — Post-hoc resolver using Epochal Live Search + an LLM judge, outputting `data/resolutions.jsonl` with verbatim evidence URLs and quotes.
- `src/env.py` — `ComboFutureSimEnv`: daily simulation environment enforcing strict visibility (`created_at <= current_date < resolution_date`), dynamic appearance of mid-series questions, Time Portal–gated `search()`, and forecast submission/scoring.
- `src/scoring.py` — Strictly proper marginal, pairwise-joint, called-off conditional, cluster perplexity, and time-weighted scoring rules.
- `tests/test_combo_futuresim.py` — Pytest suite verifying temporal invariants, cutoff guards, environment visibility, scoring properness, and v0.1 dataset integrity.

## Pilot scoring rules

- **Marginal Brier & Log Score:** $\text{BS}(p, y) = (p - y)^2$, $\text{NLL}(p, y) = -[y \log p + (1 - y)\log(1 - p)]$.
- **Pairwise Joint Brier & Combinatorial Lift:** For a coupled pair $(Y_A, Y_B) \in \{0,1\}^2$ with 4-state forecast $P_{\text{joint}}$ and independent product $P_A \times P_B$:
  $$\text{BS}_{\text{pair}}(P, y) = \sum_{s \in \{0,1\}^2} \bigl(P(s) - \mathbb{I}[s = (y_A, y_B)]\bigr)^2$$
  $$\text{Combinatorial Lift} = \text{BSS}_{\text{pair}}(P_{\text{joint}}) - \text{BSS}_{\text{pair}}(P_A \times P_B)$$
  Positive lift measures genuine cross-question dependence skill beyond marginals.
- **Called-Off Conditional Brier:** For $q = P(B=1 \mid A=c)$, scores $(q - Y_B)^2$ when $Y_A = c$ and calls off (voids) the bet otherwise. Strictly proper because $\mathbb{E}[\mathbb{I}(A=c)(q - B)^2] = P(A=c)\,\mathbb{E}[(q - B)^2 \mid A=c]$.
- **Cluster Joint Perplexity:** $\exp\bigl(\frac{1}{M}\sum_{m=1}^{M} -\log P(\mathbf{y}_m)\bigr)$.
- **Time-Weighted Aggregation:** Step-function daily average over the strictly ex-ante window $[\text{created\_at}, \text{resolution\_date} - 1]$ (forecasts on or after `resolution_date` are excluded).

## v0.1 Dataset Stats (Q1 2026)

| Metric | Value |
| --- | --- |
| Evaluation window | `2026-01-01` to `2026-03-31` |
| Generator model (cutoff) | `gpt-4o-2024-11-20` (`2023-10-01`) |
| Total binary questions | **52** |
| Initial (`t0 = 2025-12-31`) | **28** |
| Mid-series (`t1` / `t2` / `t3`) | **24** (9 at `2026-01-20`, 8 at `2026-02-15`, 7 at `2026-03-05`) |
| Coupled clusters | **7** (Macro/Markets, US Politics/Policy ×2, Conflict/Security, International Diplomacy, Tech/AI, Global Events) |
| Explicit coupled pairs | **49** |
| Resolutions (`YES` / `NO` / `AMBIGUOUS`) | **19** / **32** / **1** |
| Epochal API usage | 28 Time Portal searches (generation) + 42 Live Searches (resolution) |

## Pilot quickstart

```bash
# Run the test suite (verifies invariants, env, scoring, and v0.1 dataset)
pytest -q tests/

# Step through the simulation environment
python3 - <<'EOF'
from src.env import ComboFutureSimEnv

env = ComboFutureSimEnv("data")
obs = env.observe()
print(obs["current_date"], len(obs["open_questions"]), "open questions")
for q in obs["open_questions"]:
    env.submit_marginal(q["question_id"], 0.5)
obs = env.next_day()
EOF

# Regenerate or resolve (requires EPOCHAL_API_KEY and OPENAI_API_KEY or OPENROUTER_API_KEY)
python3 -m src.generate_dataset --model gpt-4o-2024-11-20 --output-dir data
python3 -m src.resolve_dataset --questions data/questions_ex_ante.jsonl --output data/resolutions.jsonl
```

### Reusing Epochal research

On Linux and macOS, Time Portal searches and article fetches share a private disk cache across processes in
`~/.cache/combo-futuresim/epochal`. Set `EPOCHAL_CACHE_DIR` to a private path outside Git to relocate it or to an
empty string to disable it. Keep this directory on the research host, outside the model sandbox. It can contain
later dates, private queries and licensed text. Keep each run's frozen inputs for provenance.

The key includes the API endpoint, exact UTC time and request body. A date means 23:59:59 UTC. Changing a
local result count reuses the search. Changing the article length limit requests a different page version.
Live Search always bypasses the cache. Offline replay needs no credentials and raises `FileNotFoundError` on a miss.

```python
from src.epochal_client import EpochalClient

client = EpochalClient()  # Use EpochalClient(offline=True) for cache-only replay.
results = client.time_portal_search("world news January 3, 2026", "2026-01-03")
page = client.time_portal_fetch(results.results[0]["url"], "2026-01-03")
print(client.cache_hits, client.time_portal_calls)
```
