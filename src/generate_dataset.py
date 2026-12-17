"""Ex-ante combinatorial forecasting dataset generator for Q1 2026.

Historical replay assumptions:
1. Generator model MUST be in PRE_2026_MODELS (strictly pre-2026 knowledge cutoff).
2. Generator ONLY sees Epochal Time Portal search results gated at
   Accept-Datetime: <checkpoint_date>T23:59:59Z.
3. Dynamic mid-series checkpoints (t0=2025-12-31, t1=2026-01-20, t2=2026-02-15,
   t3=2026-03-05) spawn coupled follow-on questions reacting strictly to news up to t_k.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

from src.epochal_client import EpochalClient
from src.models import BY_NAME

# Only named versions supported by this generator. The research catalogue is
# wider than the set of models which this client can actually request.
_WRITERS = ("gpt-4o-2024-11-20", "gpt-4.1-2025-04-14", "gpt-4.1-mini-2025-04-14")
_ROUTES = {prefix + name: name for name in _WRITERS for prefix in ("", "openai/")}
# Preserve the legacy lookup for callers asking about a model's reported cutoff.
# These aliases are not fixed, callable versions for historical generation.
_LOOKUP = {**_ROUTES, "anthropic/claude-sonnet-4": "claude-sonnet-4-20250514",
           "claude-sonnet-4-20250514": "claude-sonnet-4-20250514",
           "anthropic/claude-sonnet-4.5": "claude-sonnet-4-5-20250929",
           "claude-sonnet-4-5-20250929": "claude-sonnet-4-5-20250929"}
MODEL_CUTOFFS = {key: BY_NAME[name].cutoff for key, name in _LOOKUP.items()}
PRE_2026_MODELS = {key: MODEL_CUTOFFS[key][:7] for key, name in _ROUTES.items()
                   if BY_NAME[name].predates("2026-01-01")}

SERIES_END_DATE = "2026-03-31"

CHECKPOINTS: list[tuple[str, str]] = [
    ("t0", "2025-12-31"),
    ("t1", "2026-01-20"),
    ("t2", "2026-02-15"),
    ("t3", "2026-03-05"),
]

CLUSTER_SPECS: list[dict[str, Any]] = [
    {
        "cluster_id": "us-macro-fed",
        "title": "US Monetary Policy, Inflation & Rates",
        "domain": "Macro/Markets",
        "queries": {
            "t0": "Federal Reserve FOMC interest rate cut outlook January March 2026 inflation CPI",
            "t1": "Federal Reserve FOMC January 2026 rate decision CPI inflation Treasury yields",
            "t2": "Federal Reserve Powell testimony February 2026 CPI inflation March FOMC rate cut",
            "t3": "Federal Reserve March 2026 FOMC meeting rate decision PCE inflation jobs report",
        },
        "counts": {"t0": 4, "t1": 1, "t2": 1, "t3": 1},
    },
    {
        "cluster_id": "us-trade-tariffs",
        "title": "US Tariffs, Trade Policy & Retaliation",
        "domain": "US Politics/Policy",
        "queries": {
            "t0": "US tariff policy China Mexico Canada Europe trade war outlook 2026",
            "t1": "US tariffs January 2026 executive order China Canada Mexico EU trade retaliation",
            "t2": "US tariffs February 2026 steel aluminum reciprocal tariffs China EU retaliation",
            "t3": "US tariffs March 2026 Canada Mexico China implementation trade deal exemption",
        },
        "counts": {"t0": 4, "t1": 2, "t2": 1, "t3": 1},
    },
    {
        "cluster_id": "ukraine-euro-security",
        "title": "Russia-Ukraine Diplomacy & European Security",
        "domain": "Conflict/Security",
        "queries": {
            "t0": "Russia Ukraine war ceasefire negotiations NATO EU sanctions outlook 2026",
            "t1": "Russia Ukraine ceasefire talks January 2026 US aid NATO Europe sanctions",
            "t2": "Russia Ukraine peace negotiations February 2026 Munich Security Conference US talks",
            "t3": "Russia Ukraine ceasefire talks March 2026 US military aid EU defense summit",
        },
        "counts": {"t0": 4, "t1": 1, "t2": 2, "t3": 1},
    },
    {
        "cluster_id": "middle-east-security",
        "title": "Middle East Ceasefires, Iran & Red Sea",
        "domain": "International Diplomacy",
        "queries": {
            "t0": "Gaza ceasefire Israel Iran nuclear talks Red Sea Houthi outlook 2026",
            "t1": "Gaza ceasefire hostage deal January 2026 Israel Lebanon Iran Red Sea",
            "t2": "Gaza ceasefire phase two February 2026 Israel Hamas Iran nuclear sanctions",
            "t3": "Gaza ceasefire March 2026 Israel Hamas Iran nuclear talks Houthi Red Sea",
        },
        "counts": {"t0": 4, "t1": 1, "t2": 1, "t3": 1},
    },
    {
        "cluster_id": "us-china-ai-tech",
        "title": "Frontier AI, US-China Chip Controls & Tech Regulation",
        "domain": "Tech/AI",
        "queries": {
            "t0": "US China AI chip export controls Nvidia OpenAI Anthropic DeepSeek TikTok 2026",
            "t1": "AI models January 2026 OpenAI DeepSeek Anthropic US chip export controls TikTok",
            "t2": "AI frontier models February 2026 OpenAI Anthropic Google Nvidia export controls",
            "t3": "AI releases March 2026 OpenAI Anthropic Google Nvidia GTC US China tech policy",
        },
        "counts": {"t0": 4, "t1": 2, "t2": 1, "t3": 1},
    },
    {
        "cluster_id": "global-energy-markets",
        "title": "OPEC+ Supply, Oil Prices & Global Energy",
        "domain": "Global Events",
        "queries": {
            "t0": "OPEC+ oil production Brent crude price European natural gas outlook 2026",
            "t1": "OPEC+ oil output January 2026 Brent crude prices US energy sanctions Russia",
            "t2": "OPEC+ February 2026 oil supply cut Brent crude European gas storage prices",
            "t3": "OPEC+ March 2026 production increase decision Brent crude oil price",
        },
        "counts": {"t0": 4, "t1": 1, "t2": 1, "t3": 1},
    },
    {
        "cluster_id": "us-congress-governance",
        "title": "US Fiscal Policy, Congress & Governance",
        "domain": "US Politics/Policy",
        "queries": {
            "t0": "US Congress federal budget government shutdown debt ceiling tax bill outlook 2026",
            "t1": "US Congress January 2026 budget reconciliation debt ceiling shutdown deadline",
            "t2": "US Congress February 2026 government funding shutdown March deadline reconciliation",
            "t3": "US Congress March 2026 government shutdown funding bill continuing resolution",
        },
        "counts": {"t0": 4, "t1": 1, "t2": 1, "t3": 1},
    },
]


def assert_model_cutoff_before(model: str, created_at: str) -> str:
    """Require a prior snapshot and return the documented cutoff at its original precision."""
    if model not in MODEL_CUTOFFS:
        allowed = ", ".join(sorted(MODEL_CUTOFFS))
        raise ValueError(
            f"Model {model!r} is NOT in MODEL_CUTOFFS allowlist. "
            f"Refusing to generate ex-ante questions with an unverified model. "
            f"Allowed models: {allowed}"
        )
    cutoff = MODEL_CUTOFFS[model]
    if not BY_NAME[_LOOKUP[model]].predates(created_at):
        raise ValueError(
            f"Model {model!r} snapshot ({BY_NAME[_LOOKUP[model]].snapshot}) is NOT strictly before created_at ({created_at})."
        )
    return cutoff


def assert_pre_2026_model(model: str) -> str:
    """Enforce that the generator model has a strictly pre-2026 knowledge cutoff."""
    if model not in PRE_2026_MODELS:
        allowed = ", ".join(sorted(PRE_2026_MODELS))
        raise ValueError(
            f"Model {model!r} is NOT in PRE_2026_MODELS allowlist. "
            f"Refusing to generate ex-ante questions with a potentially post-2025 model. "
            f"Allowed models: {allowed}"
        )
    assert_model_cutoff_before(model, "2026-01-01")
    return PRE_2026_MODELS[model]


def call_chat_llm(
    model: str,
    system_prompt: str,
    user_prompt: str,
    provider: str = "auto",
    temperature: float = 0.2,
    max_tokens: int = 2200,
) -> str:
    """Call OpenAI or OpenRouter chat completions via stdlib urllib."""
    if provider == "auto":
        provider = "openrouter" if "/" in model else "openai"

    if provider == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
        key_name = "OPENROUTER_API_KEY"
    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        key_name = "OPENAI_API_KEY"
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")

    api_key = os.environ.get(key_name, "").strip()
    if not api_key:
        raise RuntimeError(f"Set {key_name} explicitly to enable paid {provider} requests")

    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    data = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("model") != model:
                    raise ValueError(f"Requested {model!r} but received {body.get('model')!r}")
                return body["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace")[:400]
            last_err = RuntimeError(f"LLM HTTP {exc.code} ({provider}/{model}): {err_text}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 * (2**attempt))
                continue
            raise last_err from exc
        except urllib.error.URLError as exc:
            last_err = RuntimeError(f"LLM network error ({provider}/{model}): {exc}")
            if attempt < 2:
                time.sleep(2.0 * (2**attempt))
                continue
            raise last_err from exc
    assert last_err is not None
    raise last_err


def _extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _format_news_context(results: list[dict[str, Any]]) -> str:
    lines = []
    for idx, r in enumerate(results, 1):
        pub = r.get("published_at") or "unknown-date"
        lines.append(
            f"[{idx}] {r['title']} ({pub}) — {r['url']}\n"
            f"Snippet: {r['snippet'][:600]}"
        )
    return "\n\n".join(lines)


def _validate_resolution_date(created_at: str, resolution_date: str) -> str:
    d_created = date.fromisoformat(created_at)
    d_res = date.fromisoformat(resolution_date)
    if d_created >= d_res or d_res.isoformat() != resolution_date:
        raise ValueError(
            f"Invalid resolution_date {resolution_date!r} for created_at={created_at!r}; "
            "must be a later ISO calendar day"
        )
    return resolution_date


def _check_calendar(text: str) -> None:
    """Validate explicit dates in both the question and the terms."""
    for iso in re.findall(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b", text):
        date.fromisoformat(iso)
    for month, day, year in re.findall(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", text, re.I
    ):
        date(int(year), time.strptime(month.title(), "%B").tm_mon, int(day))


def _build_t0_prompt(
    cluster: dict[str, Any],
    checkpoint_date: str,
    n_questions: int,
    news_text: str,
) -> tuple[str, str]:
    system = (
        "You are an expert forecasting market designer operating strictly on "
        f"{checkpoint_date}. You have ZERO knowledge of events after {checkpoint_date}. "
        "Design crisp, unambiguously resolvable binary YES/NO forecasting questions for Q1 2026 "
        "(deadlines may extend beyond March 31) that form a "
        "causally coupled combinatorial cluster.\n"
        "Rules:\n"
        "- Only count new events after the current day. Give an explicit start, deadline and named source.\n"
        "- Every question must be strictly binary (YES/NO), verifiable from public primary sources "
        "(official releases, Fed/BLS/EIA/OPEC/Congress/SEC/company press releases, major wire services).\n"
        "- Avoid vague wording ('significant', 'major'); specify concrete thresholds, actions, or dates.\n"
        "- Include both earlier-Q1 questions (Jan/Feb 2026) and later-Q1 questions (Mar 2026) so outcomes "
        "causally inform each other.\n"
        "- Specify 3 to 5 explicit coupled_pairs where outcome A causally informs or constrains outcome B.\n"
        "- Return valid JSON only."
    )
    user = (
        f"Cluster: {cluster['title']} (id: {cluster['cluster_id']}, domain: {cluster['domain']})\n"
        f"Current date (strict cutoff): {checkpoint_date}\n"
        f"Generate exactly {n_questions} binary YES/NO questions.\n\n"
        f"Epochal Time Portal news strictly up to {checkpoint_date}T23:59:59Z:\n"
        f"{news_text}\n\n"
        "Return JSON with schema:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "local_idx": 1,\n'
        '      "question": "Will ... before/by <date>?",\n'
        '      "resolution_date": "YYYY-MM-DD",\n'
        '      "resolution_criteria": "Resolves YES if ... according to <primary source>. Otherwise NO."\n'
        "    }\n"
        "  ],\n"
        '  "coupled_pairs": [\n'
        "    {\n"
        '      "idx_a": 1,\n'
        '      "idx_b": 2,\n'
        '      "rationale": "One sentence explaining the causal/informational coupling between A and B."\n'
        "    }\n"
        "  ]\n"
        "}"
    )
    return system, user


def _build_followup_prompt(
    cluster: dict[str, Any],
    checkpoint: str,
    checkpoint_date: str,
    n_questions: int,
    existing_questions: list[dict[str, Any]],
    news_text: str,
) -> tuple[str, str]:
    existing_summary = "\n".join(
        f"- {q['question_id']} (created {q['created_at']}, resolves {q['resolution_date']}): {q['question']}"
        for q in existing_questions
    )
    system = (
        "You are an expert forecasting market designer operating strictly on "
        f"{checkpoint_date}. You have ZERO knowledge of events after {checkpoint_date}. "
        "Your job is to spawn NEW mid-series follow-on binary YES/NO forecasting questions "
        f"that react directly to news developments up to {checkpoint_date} and couple with "
        "existing open or recently resolved questions in the same cluster.\n"
        "Rules:\n"
        f"- Every new question MUST have resolution_date strictly AFTER {checkpoint_date} "
        "and may remain open at the end of the replay.\n"
        "- Only count new events after the current day. Give an explicit start, deadline and named source.\n"
        "- Do NOT duplicate any existing question.\n"
        "- Every new question must be concrete, binary YES/NO, and verifiable from primary public sources.\n"
        "- Link each new question to at least one existing question in coupled_pairs.\n"
        "- Return valid JSON only."
    )
    user = (
        f"Cluster: {cluster['title']} (id: {cluster['cluster_id']}, domain: {cluster['domain']})\n"
        f"Checkpoint: {checkpoint} | Current date (strict cutoff): {checkpoint_date}\n"
        f"Generate exactly {n_questions} NEW mid-series binary YES/NO question(s).\n\n"
        f"Existing questions in this cluster:\n{existing_summary}\n\n"
        f"Epochal Time Portal news strictly up to {checkpoint_date}T23:59:59Z:\n"
        f"{news_text}\n\n"
        "Return JSON with schema:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "local_idx": 1,\n'
        '      "parent_question_id": "<existing question_id this follows up on>",\n'
        '      "question": "Will ...?",\n'
        '      "resolution_date": "YYYY-MM-DD",\n'
        '      "resolution_criteria": "Resolves YES if ... according to <primary source>. Otherwise NO."\n'
        "    }\n"
        "  ],\n"
        '  "coupled_pairs": [\n'
        "    {\n"
        '      "existing_qid": "<existing question_id>",\n'
        '      "new_local_idx": 1,\n'
        '      "rationale": "One sentence explaining how the existing question and new follow-on are coupled."\n'
        "    }\n"
        "  ]\n"
        "}"
    )
    return system, user


def generate_dataset(
    model: str = "gpt-4o-2024-11-20",
    provider: str = "auto",
    output_dir: Path = Path("data"),
) -> dict[str, Any]:
    """Run full ex-ante generation across all clusters and checkpoints."""
    cutoff = assert_pre_2026_model(model)
    client = EpochalClient()

    output_dir.mkdir(parents=True, exist_ok=True)
    all_questions: list[dict[str, Any]] = []
    clusters_out: list[dict[str, Any]] = []

    for cluster in CLUSTER_SPECS:
        cid = cluster["cluster_id"]
        cluster_questions: list[dict[str, Any]] = []
        cluster_pairs: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()

        print(f"\n=== Cluster: {cid} ({cluster['domain']}) ===", flush=True)

        for checkpoint, cp_date in CHECKPOINTS:
            assert_model_cutoff_before(model, cp_date)
            n_q = cluster["counts"][checkpoint]
            query = cluster["queries"][checkpoint]
            resp = client.time_portal_search(query=query, as_of=cp_date, max_results=6)
            sources = [r for r in resp.results if r["url"] and r["published_at"]]
            if not sources:
                raise ValueError("No independently dated sources for this checkpoint")
            news_text = _format_news_context(sources)
            source_urls = [r["url"] for r in sources]

            if checkpoint == "t0":
                sys_p, usr_p = _build_t0_prompt(cluster, cp_date, n_q, news_text)
            else:
                sys_p, usr_p = _build_followup_prompt(
                    cluster, checkpoint, cp_date, n_q, cluster_questions, news_text
                )

            raw = call_chat_llm(model=model, system_prompt=sys_p, user_prompt=usr_p, provider=provider)
            # Preserve the exact writer inputs privately. The public row commits
            # to their bytes without redistributing article text.
            bundle = json.dumps(dict(as_of=resp.as_of, request_id=resp.request_id,
                                     query=query, sources=sources, model=model,
                                     system=sys_p, prompt=usr_p, completion=raw),
                                ensure_ascii=False, sort_keys=True).encode()
            digest = hashlib.sha256(bundle).hexdigest()
            archive = Path(os.getenv("FUTURESIM_ARCHIVE", Path.home() / ".local/share/combo-futuresim"))
            archive.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = archive / f"{digest}.json"
            try:
                with path.open("xb") as f:
                    f.write(bundle)
            except FileExistsError:
                if path.read_bytes() != bundle:
                    raise ValueError("Writer archive does not match its digest")
            parsed = _extract_json(raw)
            prior_ids = {q["question_id"] for q in cluster_questions}
            local_to_qid: dict[int, str] = {}
            new_qs = parsed.get("questions", [])[:n_q]
            for seq_idx, item in enumerate(new_qs, 1):
                local_idx = int(item.get("local_idx", seq_idx))
                qid = f"{cid}-{checkpoint}-{seq_idx:02d}"
                res_date = _validate_resolution_date(cp_date, item["resolution_date"].strip())
                _check_calendar(item["question"] + " " + item["resolution_criteria"])
                if local_idx in local_to_qid:
                    raise ValueError("Duplicate question index")
                q_text = item["question"].strip()
                if not q_text.endswith("?"):
                    q_text += "?"

                record: dict[str, Any] = {
                    "question_id": qid,
                    "cluster_id": cid,
                    "domain": cluster["domain"],
                    "checkpoint": checkpoint,
                    "created_at": cp_date,
                    "epochal_as_of": cp_date,
                    "resolution_date": res_date,
                    "replay_end": SERIES_END_DATE,
                    "question": q_text,
                    "resolution_criteria": item["resolution_criteria"].strip(),
                    "generator_model": model,
                    "generator_knowledge_cutoff": cutoff,
                    "epochal_query": query,
                    "source_urls": source_urls,
                    "writer_bundle_sha256": digest,
                }
                if checkpoint != "t0":
                    parent_qid = item.get("parent_question_id")
                    if parent_qid not in prior_ids:
                        raise ValueError("Follow-up must name an existing question")
                    record["parent_question_id"] = parent_qid
                local_to_qid[local_idx] = qid
                cluster_questions.append(record)
                all_questions.append(record)

            # Register coupled pairs
            valid_cluster_ids = {q["question_id"] for q in cluster_questions}
            for pair in parsed.get("coupled_pairs", []):
                if checkpoint == "t0":
                    qa = local_to_qid.get(int(pair.get("idx_a", -1)))
                    qb = local_to_qid.get(int(pair.get("idx_b", -1)))
                else:
                    qa = pair.get("existing_qid")
                    qb = local_to_qid.get(int(pair.get("new_local_idx", -1)))
                rationale = (pair.get("rationale") or "").strip()
                if (
                    qa
                    and qb
                    and qa != qb
                    and qa in valid_cluster_ids
                    and qb in valid_cluster_ids
                    and rationale
                ):
                    key = (min(qa, qb), max(qa, qb))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        cluster_pairs.append(
                            {
                                "qid_a": qa,
                                "qid_b": qb,
                                "rationale": rationale,
                                "created_at": cp_date,
                            }
                        )

            print(
                f"  [{checkpoint} @ {cp_date}] +{len(new_qs)} questions "
                f"(TimePortal calls so far: {client.time_portal_calls})",
                flush=True,
            )

        clusters_out.append(
            {
                "cluster_id": cid,
                "title": cluster["title"],
                "domain": cluster["domain"],
                "question_ids": [q["question_id"] for q in cluster_questions],
                "coupled_pairs": cluster_pairs,
            }
        )

    questions_path = output_dir / "questions_ex_ante.jsonl"
    with questions_path.open("w", encoding="utf-8") as f:
        for q in sorted(all_questions, key=lambda q: (q["created_at"], q["question_id"])):
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    clusters_path = output_dir / "clusters.json"
    with clusters_path.open("w", encoding="utf-8") as f:
        json.dump(clusters_out, f, indent=2, ensure_ascii=False)
        f.write("\n")

    summary = {
        "total_questions": len(all_questions),
        "t0_questions": sum(1 for q in all_questions if q["checkpoint"] == "t0"),
        "mid_series_questions": sum(1 for q in all_questions if q["checkpoint"] != "t0"),
        "clusters": len(clusters_out),
        "coupled_pairs": sum(len(c["coupled_pairs"]) for c in clusters_out),
        "time_portal_calls": client.time_portal_calls,
        "generator_model": model,
        "generator_knowledge_cutoff": cutoff,
    }
    print("\nGeneration summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ex-ante Q1 2026 combo-futuresim dataset.")
    parser.add_argument(
        "--model",
        default="gpt-4o-2024-11-20",
        help="Strictly pre-2026 generator model (enforced against PRE_2026_MODELS).",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "openai", "openrouter"],
        help="LLM API provider (auto detects openrouter if model contains '/').",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Output directory for questions_ex_ante.jsonl and clusters.json.",
    )
    args = parser.parse_args()
    generate_dataset(model=args.model, provider=args.provider, output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()
