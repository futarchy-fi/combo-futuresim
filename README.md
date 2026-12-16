# combo-futuresim

**306 historical market questions** across every day of the [FutureSim window](https://github.com/OpenForecaster/futuresim/blob/908322f/configs/minimalHarness/aljazeera2026Q1_codex_gpt55_lancedb_search.yaml), December 31, 2025 through March 28, 2026. The average forecast horizon is 18.9 days and the median is 19 days.

[Browse questions and rules](data/2026Q1/browse.csv) · [JSONL with sources](data/2026Q1/questions.jsonl) · [Model catalogue](data/models.csv)

## Replay one day

Run locally with Python 3.11 or newer. The reader needs no API key.

```sh
python -m src.catalogue 2026-02-09
python -m src.catalogue 2026-02-09 --jsonl
```

On February 9, two related questions ask whether Nvidia’s data center share of revenue will rise year over year and whether its stock will outperform the S&P 500 across earnings. The first uses the company’s financial tables. The second uses closing prices on either side of the announcement. Each can resolve independently.

- **When to forecast** — Give the agent only that day’s output at 23:59:59 UTC. Restrict its research tools to the same cutoff. The full file, future batches and live links can disclose later events.
- **What to forecast** — Provide one probability per outcome in the listed order. The set has 108 binary, 157 ordered and 41 categorical questions. A cluster groups related questions without asserting a logical implication or causal link.
- **When to resolve** — Each rule defines its evidence, window and void conditions. A void cancels the question. The target date is the expected event or observation date. Record the first time a ruling can be supported separately. Keep open questions, including the 41 with targets beyond March 28.

This release contains questions only. Historical rulings and first-publication times still need separate verification before scoring. The legacy simulator and labels below belong to a different binary pilot.

## Blind review

Two independent reviewers read the questions in creation order, with access to the dated excerpts behind each question. One checked whether the premises and answer choices had contemporary support. The other checked whether the outcome was still uncertain and the rule could settle it. Neither received an answer key, live search or future batches in advance. Both used modern models, so remembered facts remain a risk.

The [review file](data/2026Q1/audit.jsonl) preserves both reasons and the more conservative verdict for each question. Each row binds the entire original question, including the evidence references, to a SHA-256 digest. A pass means both reviewers accepted it. Review flags a gap in the evidence or terms. Exclude identifies a defect severe enough to remove the question from play. A weak source alone does not establish hindsight. The original questions stay intact.

## How the questions were made

1. Search Epochal Time Portal at each day’s UTC cutoff. The [five daily searches](src/daily_sources.py) cover calendars, news, financial markets, Metaculus and Polymarket. Two more cover science and public affairs. Additional dated searches check events such as elections, company announcements and release schedules. Discard undated and future records. Use only titles from forecasting sites because page bodies can contain later prices or resolutions.
2. Build two sets of candidates. The 191 event questions start from a curated calendar or dated announcement. The 115 daily questions come from matching that day’s leads to financial indicators or public attention. The daily routine avoids reusing a lead or overlapping measurement windows for the same indicator. It measures readership using English Wikipedia page views.
3. Rank template questions with a [frozen February 2024 model](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a). For each event, average the best similarity to the event sources and the best similarity to that day’s background. For daily proposals, use the best matching lead. Ten daily proposals had just one eligible question. Keep the first candidate on a tie. Outcomes play no role in the ranking.
4. Save the chosen wording, options, terms and source dates. The [selection code](src/selection.py) can verify a question against its private input packet. Each published row includes hashes of the packet and its cited inputs. The archive retains dated text and alternate proposals privately. A public URL may have changed since collection.

**Limits of the reconstruction.** The calendar, searches, templates and thresholds were designed retrospectively. A dated index can contain later edits. Freezing the selector and checking timestamps reduce leakage risk but cannot eliminate hindsight in the candidate pool. The public files support day-by-day forecasting. Reproducing the selection itself requires the original private inputs.

All 306 selections reproduced from the archived packets using normalized first-token embeddings with a 128-token limit. FRED and Wikimedia supplied observations for all 115 daily windows when checked. Historical vintages, exact release times and settlements require their own evidence.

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
