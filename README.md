# combo-futuresim

**Experimental historical market simulator.** The 52 questions in v0.1 are drafts. Seven refer to February 29, 2026, and two oil supply rulings cite decisions from 2023. Use this release for testing the software. Question timing and outcomes still need review before scoring models.

### Which models predate a replay?

Browse the [model catalogue](data/models.csv) or run `python -m src.models 2025-12-31` to check a replay date. The optional date tests whether a fixed version predates that day. A publisher’s knowledge cutoff can precede later tuning. For example, the November 2024 GPT-4o snapshot reports an October 2023 cutoff. We require the version itself to predate the day too. A reconstructed historical model like Talkie remains experimental. Its authors [report knowledge of post-1930 events](https://talkie-lm.com/).

The generator checks supported model identifiers and the version returned by the provider. A date check says nothing about endpoint availability, prior messages, search terms, or the contents of retrieved documents. Keep the answer key and all later evidence outside the writer’s context.

See [LLM Knowledge Cutoff Dates](https://github.com/HaoooWang/llm-knowledge-cutoff-dates) for reported dates, [Awesome Vintage LLMs](https://github.com/entanglr/awesome-vintage-llms) for historical models and [Knowledge Cutoff Benchmark](https://github.com/apoorvumang/knowledge-cutoff) for monthly recall tests. The [published results](https://github.com/apoorvumang/knowledge-cutoff/tree/958bd21df1a2346471453972232f930ff0791af4/docs) put GPT-4o’s estimated cutoff before the first month tested (January 2024). The [run used the alias](https://github.com/apoorvumang/knowledge-cutoff/blob/958bd21df1a2346471453972232f930ff0791af4/models.yaml) `gpt-4o`. We can’t assign that estimate to the November 2024 snapshot. Poor recall after a date doesn’t rule out knowledge of a particular outcome.

### Daily sources for the next catalogue

Start with the [FutureSim replay window](https://github.com/OpenForecaster/futuresim/blob/908322f/configs/minimalHarness/aljazeera2026Q1_codex_gpt55_lancedb_search.yaml) from December 31, 2025 through March 28, 2026. The median of the 330 original question durations was 10 days. Aim for roughly one to three weeks and keep questions that remain open at the end.

`python -m src.daily_sources 2026-01-01 /path/to/private/archive --fetch` runs five date-based Epochal searches for calendars, news, financial markets, Metaculus and Polymarket. Omit `--fetch` for offline replay. Keep the archive and command output private. The searches use the same wording every day except for dates, so the operator need not choose events with hindsight.

These are leads for a writer. A dated page can carry edits. For forecasting sites the reader strips the body, which can reveal final prices or answers. Verify the question was still open and the terms were already public. A scheduled release date can change. Keep the original terms and record the first public evidence separately. The 52-question pilot below used a different procedure.

## Why question timing matters

Retrospective forecasting benchmarks that author questions *after* the evaluation window ends suffer from **ex-post selection and trivia leakage**:
- Question writers know which tail events happened, biasing base rates and phrasing toward realized outcomes.
- Independent single-question evaluation ignores whether an agent models **joint dependence** across coupled events (e.g., an inflation print informing an FOMC rate decision, or US tariffs triggering retaliation).

The original pilot used these controls.
1. **Strictly ex-ante question generation:** Every question is created by a model whose knowledge cutoff is strictly before the question's `created_at` date (a dated version must also predate the market), using **only** Epochal Time Portal search results gated at `Accept-Datetime: <created_at>T23:59:59Z`.
2. **Dynamic mid-series question creation:** Coupled clusters open at `t0 = 2025-12-31` and spawn new follow-on questions at `t1 = 2026-01-20`, `t2 = 2026-02-15`, and `t3 = 2026-03-05`, reacting strictly to Time Portal news up to each checkpoint `t_k`.
3. **Combinatorial structure & scoring:** Questions are grouped into causally coupled clusters with explicit `coupled_pairs` `(qid_a, qid_b, rationale)` and scored on marginal, pairwise-joint, conditional, and cluster-level proper scoring rules.

### Reproducing a question

New runs preserve the exact messages, dated source snippets, archive request ID and raw completion in a private file named by its SHA-256 under `~/.local/share/combo-futuresim`. Set `FUTURESIM_ARCHIVE` to use a different private directory. The public question includes the digest and all input URLs. An archive time mismatch, invalid calendar date, or unknown parent stops generation. The v0.1 files predate that archive.

Questions are emitted in creation order. In this pilot `resolution_date` is the scheduled deadline. A deadline after `replay_end` remains open and the resolver skips it. A matching quotation only confirms what the source says. It cannot prove that the event happened in the right window or that a reported number is the right series. The pilot still uses four proposal dates and a retrospective judge. Neither the original labels nor a missing label establish when a decision became public.

## Repository layout

- `src/epochal_client.py` — Stdlib `urllib` client for Epochal Time Portal (`/v1/time-portal/search` with `Accept-Datetime`) and Live Search (`/v1/search`).
- `src/generate_dataset.py` — Ex-ante generator enforcing `MODEL_CUTOFFS[model] < created_at` (and `PRE_2026_MODELS` for Q1 2026), outputting `data/questions_ex_ante.jsonl` and `data/clusters.json`.
- `src/resolve_dataset.py` — Post-hoc resolver using Epochal Live Search + an LLM judge, outputting `data/resolutions.jsonl` with verbatim evidence URLs and quotes.
- `src/env.py` — `ComboFutureSimEnv`: daily simulation environment enforcing strict visibility (`created_at <= current_date < resolution_date`), dynamic appearance of mid-series questions, Time Portal–gated `search()`, and forecast submission/scoring.
- `src/scoring.py` — Strictly proper marginal, pairwise-joint, called-off conditional, cluster perplexity, and time-weighted scoring rules.
- `tests/test_combo_futuresim.py` — Pytest suite verifying temporal invariants, cutoff guards, environment visibility, scoring properness, and v0.1 dataset integrity.

## Scoring rules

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

## Quickstart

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
