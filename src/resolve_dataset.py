"""Post-hoc dataset resolver using Epochal Live Search + an LLM judge.

Reads frozen ex-ante questions from data/questions_ex_ante.jsonl, retrieves post-hoc
evidence via Epochal Live Search (/v1/search), and writes grounded resolutions
(YES / NO / AMBIGUOUS) with exact source URLs and verbatim quotes to data/resolutions.jsonl.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.epochal_client import EpochalClient
from src.generate_dataset import _extract_json, call_chat_llm

VALID_RESOLUTIONS = {"YES", "NO", "AMBIGUOUS"}


def _build_search_query(q: dict[str, Any]) -> str:
    """Turn a binary question into a concise Epochal Live Search query."""
    text = q["question"].strip().rstrip("?")
    # Strip leading "Will " / "Does " / "Did "
    for prefix in ("Will ", "Did ", "Does ", "Has ", "Have "):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return f"{text} {q['resolution_date'][:7]}"


def _format_evidence(results: list[dict[str, Any]]) -> str:
    blocks = []
    for i, r in enumerate(results, 1):
        pub = r.get("published_at") or "unknown-date"
        blocks.append(
            f"[{i}] Title: {r['title']}\n"
            f"URL: {r['url']}\n"
            f"Published: {pub}\n"
            f"Snippet: {r['snippet']}"
        )
    return "\n\n".join(blocks)


def _judge_question(
    q: dict[str, Any],
    evidence: list[dict[str, Any]],
    model: str,
    provider: str,
) -> dict[str, Any]:
    system = (
        "You are a strict, impartial forecasting market resolution judge. "
        "Resolve the binary question to YES, NO, or AMBIGUOUS using ONLY the provided "
        "Epochal Live Search evidence.\n"
        "Rules:\n"
        "- Follow the resolution_criteria and resolution_date strictly.\n"
        "- Resolve YES only if the evidence conclusively shows the event occurred on or before resolution_date.\n"
        "- Resolve NO if the evidence conclusively shows the event did NOT occur by resolution_date "
        "(e.g., official decision went the other way, deadline passed without the event, or official data "
        "shows the threshold was not met).\n"
        "- Resolve AMBIGUOUS if the evidence is insufficient, contradictory, or does not cover the "
        "relevant date/metric.\n"
        "- evidence_urls MUST be copied verbatim from the provided search results.\n"
        "- evidence_quotes MUST be 1-2 short verbatim quotes (each under 180 characters) from the provided snippets.\n"
        "- Return valid JSON only."
    )
    user = (
        f"Question ID: {q['question_id']}\n"
        f"Question: {q['question']}\n"
        f"Only events after {q['created_at']} and within the stated terms qualify.\n"
        f"Resolution Date: {q['resolution_date']}\n"
        f"Resolution Criteria: {q['resolution_criteria']}\n\n"
        f"Epochal Live Search Evidence:\n{_format_evidence(evidence)}\n\n"
        "Return JSON:\n"
        "{\n"
        '  "resolution": "YES" | "NO" | "AMBIGUOUS",\n'
        '  "evidence_urls": ["https://..."],\n'
        '  "evidence_quotes": ["short exact quote from snippet (<180 chars)"],\n'
        '  "rationale": "Concise 1-2 sentence explanation citing dates/numbers."\n'
        "}"
    )
    parsed: dict[str, Any] | None = None
    for attempt in range(2):
        raw = call_chat_llm(
            model=model,
            system_prompt=system,
            user_prompt=user,
            provider=provider,
            temperature=0.0,
            max_tokens=1400,
        )
        try:
            parsed = _extract_json(raw)
            break
        except json.JSONDecodeError:
            if attempt == 0:
                user += "\nIMPORTANT: Keep JSON compact and under 600 characters total."
                continue
            parsed = {
                "resolution": "AMBIGUOUS",
                "evidence_urls": [],
                "evidence_quotes": [],
                "rationale": "Judge JSON output could not be parsed cleanly.",
            }
    assert parsed is not None
    verdict = str(parsed.get("resolution", "AMBIGUOUS")).strip().upper()
    if verdict not in VALID_RESOLUTIONS:
        verdict = "AMBIGUOUS"

    allowed_urls = {r["url"] for r in evidence if r.get("url")}
    urls = [u for u in parsed.get("evidence_urls", []) if u in allowed_urls]
    quotes = [str(qt).strip() for qt in parsed.get("evidence_quotes", []) if str(qt).strip()]
    if not urls or len(urls) != len(parsed.get("evidence_urls", [])) or not quotes or any(
        not any(r["url"] in urls and quote in r["snippet"] for r in evidence)
        for quote in quotes
    ):
        verdict = "AMBIGUOUS"
    return {
        "resolution": verdict,
        "evidence_urls": urls,
        "evidence_quotes": quotes[:3],
        "rationale": str(parsed.get("rationale", "")).strip(),
    }


def _dedupe_results(results: list[dict[str, Any]], max_items: int = 10) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in results:
        u = r.get("url") or ""
        if u and u in seen:
            continue
        if u:
            seen.add(u)
        out.append(r)
        if len(out) >= max_items:
            break
    return out


def resolve_dataset(
    questions_path: Path = Path("data/questions_ex_ante.jsonl"),
    output_path: Path = Path("data/resolutions.jsonl"),
    judge_model: str = "gpt-4o-2024-11-20",
    provider: str = "auto",
    max_live_searches: int = 45,
) -> dict[str, Any]:
    """Resolve all questions in questions_ex_ante.jsonl via Epochal Live Search."""
    with questions_path.open("r", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    # A deadline after the observation window is still open. Never look it up.
    questions = [q for q in questions if not q.get("replay_end") or q["resolution_date"] <= q["replay_end"]]
    client = EpochalClient()
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in questions:
        by_cluster[q["cluster_id"]].append(q)

    # Pass 1: batch questions in pairs within each cluster to keep Live Search calls efficient (~25-35)
    # and pool cluster-level evidence so sibling questions share retrieved primary sources.
    results_by_qid: dict[str, dict[str, Any]] = {}
    evidence_by_qid: dict[str, list[dict[str, Any]]] = {}
    queries_by_qid: dict[str, list[str]] = defaultdict(list)
    resolved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for cid, qs in by_cluster.items():
        print(f"\n=== Resolving cluster: {cid} ({len(qs)} questions) ===", flush=True)
        cluster_pool: list[dict[str, Any]] = []
        batch_evidence: dict[str, list[dict[str, Any]]] = {}

        # Pairwise queries inside the cluster
        for i in range(0, len(qs), 2):
            pair = qs[i : i + 2]
            if client.live_search_calls >= max_live_searches:
                break
            if len(pair) == 2:
                q_str = f"{_build_search_query(pair[0])} | {_build_search_query(pair[1])}"
                # Keep query crisp (<180 chars)
                if len(q_str) > 180:
                    q_str = _build_search_query(pair[0])
            else:
                q_str = _build_search_query(pair[0])

            resp = client.live_search(q_str, max_results=8)
            cluster_pool.extend(resp.results)
            for q in pair:
                batch_evidence[q["question_id"]] = resp.results
                queries_by_qid[q["question_id"]].append(q_str)

        for q in qs:
            qid = q["question_id"]
            combined = _dedupe_results(batch_evidence.get(qid, []) + cluster_pool, max_items=10)
            evidence_by_qid[qid] = combined
            judged = _judge_question(q, combined, model=judge_model, provider=provider)
            results_by_qid[qid] = judged
            print(f"  {qid}: {judged['resolution']}", flush=True)

    # Pass 2: targeted fallback search for AMBIGUOUS questions while within search budget
    ambiguous_qs = [q for q in questions if results_by_qid[q["question_id"]]["resolution"] == "AMBIGUOUS"]
    if ambiguous_qs and client.live_search_calls < max_live_searches:
        print(
            f"\n=== Pass 2: targeted search for {len(ambiguous_qs)} AMBIGUOUS questions "
            f"(budget remaining: {max_live_searches - client.live_search_calls}) ===",
            flush=True,
        )
        for q in ambiguous_qs:
            if client.live_search_calls >= max_live_searches:
                break
            qid = q["question_id"]
            q_str = _build_search_query(q)
            resp = client.live_search(q_str, max_results=8)
            queries_by_qid[qid].append(q_str)
            combined = _dedupe_results(resp.results + evidence_by_qid.get(qid, []), max_items=10)
            judged = _judge_question(q, combined, model=judge_model, provider=provider)
            results_by_qid[qid] = judged
            print(f"  {qid} (retry): {judged['resolution']}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"YES": 0, "NO": 0, "AMBIGUOUS": 0}
    with output_path.open("w", encoding="utf-8") as f:
        for q in questions:
            qid = q["question_id"]
            judged = results_by_qid[qid]
            counts[judged["resolution"]] += 1
            row = {
                "question_id": qid,
                "cluster_id": q["cluster_id"],
                "resolution": judged["resolution"],
                "resolution_date": q["resolution_date"],
                "resolved_at": resolved_at,
                "evidence_urls": judged["evidence_urls"],
                "evidence_quotes": judged["evidence_quotes"],
                "rationale": judged["rationale"],
                "judge_model": judge_model,
                "search_queries": queries_by_qid[qid],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_resolved": len(questions),
        "breakdown": counts,
        "live_search_calls": client.live_search_calls,
        "judge_model": judge_model,
    }
    print("\nResolution summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve combo-futuresim questions via Epochal Live Search.")
    parser.add_argument("--questions", default="data/questions_ex_ante.jsonl")
    parser.add_argument("--output", default="data/resolutions.jsonl")
    parser.add_argument("--judge-model", default="gpt-4o-2024-11-20")
    parser.add_argument("--provider", default="auto", choices=["auto", "openai", "openrouter"])
    parser.add_argument("--max-live-searches", type=int, default=45)
    args = parser.parse_args()
    resolve_dataset(
        questions_path=Path(args.questions),
        output_path=Path(args.output),
        judge_model=args.judge_model,
        provider=args.provider,
        max_live_searches=args.max_live_searches,
    )


if __name__ == "__main__":
    main()
