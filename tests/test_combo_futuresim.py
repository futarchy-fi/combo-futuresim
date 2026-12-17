"""Pytest suite for combo-futuresim: invariants, scoring rules, and v0.1 dataset validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.env import ComboFutureSimEnv
from src.epochal_client import EpochalSearchResponse, normalize_accept_datetime
from src.generate_dataset import (
    MODEL_CUTOFFS,
    PRE_2026_MODELS,
    SERIES_END_DATE,
    assert_model_cutoff_before,
    assert_pre_2026_model,
)
from src.scoring import (
    aggregate_called_off_conditional_brier,
    brier_score,
    brier_skill_score,
    called_off_conditional_brier,
    cluster_joint_perplexity,
    combinatorial_lift,
    independent_joint,
    log_score,
    pairwise_joint_brier,
    time_weighted_score,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


# ---------------------------------------------------------------------------
# 1. Pre-2026 model guard & Epochal Accept-Datetime formatting
# ---------------------------------------------------------------------------


def test_pre_2026_model_guard_accepts_allowlisted() -> None:
    for model, cutoff in PRE_2026_MODELS.items():
        assert assert_pre_2026_model(model) == cutoff
        assert cutoff < "2026-01"


def test_generalized_model_cutoff_before_created_at() -> None:
    # Works for any future window (e.g. Q4 2026) when cutoff < created_at
    assert assert_model_cutoff_before("anthropic/claude-sonnet-4", "2026-10-01") == MODEL_CUTOFFS["anthropic/claude-sonnet-4"]
    # Rejects when created_at is on or before the model's knowledge cutoff
    with pytest.raises(ValueError, match="NOT strictly before"):
        assert_model_cutoff_before("anthropic/claude-sonnet-4", "2025-03-31")
    with pytest.raises(ValueError, match="NOT strictly before"):
        assert_model_cutoff_before("anthropic/claude-sonnet-4.5", "2025-06-15")


@pytest.mark.parametrize(
    "bad_model",
    [
        "openai/gpt-5.2-2026-02",
        "anthropic/claude-opus-4.6",
        "google/gemini-3-pro",
        "gpt-4o",  # unpinned floating alias must be rejected
        "unknown-model",
    ],
)
def test_pre_2026_model_guard_rejects_post_2025_or_unpinned(bad_model: str) -> None:
    with pytest.raises(ValueError, match="PRE_2026_MODELS"):
        assert_pre_2026_model(bad_model)


def test_accept_datetime_normalization() -> None:
    assert normalize_accept_datetime("2025-12-31") == "2025-12-31T23:59:59Z"
    assert normalize_accept_datetime("2026-01-20T23:59:59Z") == "2026-01-20T23:59:59Z"
    with pytest.raises(ValueError):
        normalize_accept_datetime("2026/01/20")


# ---------------------------------------------------------------------------
# 2. Pairwise joint Brier & combinatorial lift on correlated outcomes
# ---------------------------------------------------------------------------


def test_pairwise_joint_brier_strictly_beats_independent_on_correlated_outcomes() -> None:
    # True DGP: strongly positively correlated pair (P(0,0)=0.45, P(1,1)=0.45, P(0,1)=0.05, P(1,0)=0.05)
    # Marginals are both 0.5, so independent product is uniform (0.25 each).
    p_true = {(0, 0): 0.45, (0, 1): 0.05, (1, 0): 0.05, (1, 1): 0.45}
    p_ind = independent_joint(0.5, 0.5)

    # Exact expectation under true DGP
    exp_joint = sum(p_true[s] * pairwise_joint_brier(p_true, s[0], s[1]) for s in p_true)
    exp_ind = sum(p_true[s] * pairwise_joint_brier(p_ind, s[0], s[1]) for s in p_true)
    assert exp_joint < exp_ind

    # Empirical batch matching DGP proportions (20 samples)
    outcomes = [(0, 0)] * 9 + [(1, 1)] * 9 + [(0, 1)] * 1 + [(1, 0)] * 1
    res = combinatorial_lift(
        joint_forecasts=[p_true] * len(outcomes),
        marginal_pairs=[(0.5, 0.5)] * len(outcomes),
        outcomes=outcomes,
    )
    assert res["joint_brier"] < res["independent_brier"]
    assert res["bss_joint"] > res["bss_independent"]
    assert res["combinatorial_lift"] > 0.2


def test_combinatorial_lift_is_zero_for_independent_forecast() -> None:
    p_ind = independent_joint(0.7, 0.3)
    res = combinatorial_lift(
        joint_forecasts=[p_ind, p_ind],
        marginal_pairs=[(0.7, 0.3), (0.7, 0.3)],
        outcomes=[(1, 0), (0, 1)],
    )
    assert res["combinatorial_lift"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Called-off conditional Brier properness
# ---------------------------------------------------------------------------


def test_called_off_conditional_brier_is_strictly_proper() -> None:
    # True joint distribution: P(A=1) = 0.4, P(B=1 | A=1) = 0.75
    p_a1 = 0.4
    q_star = 0.75

    def expected_called_off_loss(q: float) -> float:
        # E[I(A=1) * (q - B)^2] = P(A=1, B=1)*(q-1)^2 + P(A=1, B=0)*(q-0)^2 + P(A=0)*0
        loss_11 = called_off_conditional_brier(q, y_a=1, y_b=1)
        loss_10 = called_off_conditional_brier(q, y_a=1, y_b=0)
        assert loss_11 is not None and loss_10 is not None
        assert called_off_conditional_brier(q, y_a=0, y_b=1) is None
        assert called_off_conditional_brier(q, y_a=0, y_b=0) is None
        return p_a1 * (q_star * loss_11 + (1.0 - q_star) * loss_10)

    opt = expected_called_off_loss(q_star)
    for q_alt in [0.0, 0.25, 0.5, 0.70, 0.80, 0.95, 1.0]:
        assert opt < expected_called_off_loss(q_alt)

    agg = aggregate_called_off_conditional_brier(
        forecasts=[0.8, 0.8, 0.2],
        y_a_list=[1, 0, 1],
        y_b_list=[1, 1, 0],
    )
    assert agg["n_total"] == 3
    assert agg["n_triggered"] == 2
    assert agg["n_called_off"] == 1
    assert agg["mean_triggered_brier"] == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# 4. Marginal scores, cluster joint perplexity & time-weighted aggregation
# ---------------------------------------------------------------------------


def test_marginal_and_cluster_perplexity_and_time_weighting() -> None:
    assert brier_score(0.8, 1) == pytest.approx(0.04)
    assert log_score(0.5, 1) == pytest.approx(math.log(2))
    assert brier_skill_score(0.10, 0.25) == pytest.approx(0.60)
    assert cluster_joint_perplexity([0.25, 0.25]) == pytest.approx(4.0)

    # Window [2026-01-01, 2026-01-04] (4 days, since resolution_date=2026-01-05)
    # Day 1-2: score 0.25; Day 3-4: score 0.05; Day 5 (resolution day): 0.0 MUST be ignored!
    tw = time_weighted_score(
        dated_scores=[
            ("2026-01-01", 0.25),
            ("2026-01-03", 0.05),
            ("2026-01-05", 0.00),  # ex-post leakage attempt
        ],
        created_at="2026-01-01",
        resolution_date="2026-01-05",
    )
    assert tw == pytest.approx((0.25 * 2 + 0.05 * 2) / 4)


# ---------------------------------------------------------------------------
# 5. Generated v0.1 dataset schema & temporal invariants
# ---------------------------------------------------------------------------


def test_generated_dataset_ex_ante_invariants_and_schema() -> None:
    q_path = DATA_DIR / "questions_ex_ante.jsonl"
    c_path = DATA_DIR / "clusters.json"
    r_path = DATA_DIR / "resolutions.jsonl"

    assert q_path.exists(), "Missing data/questions_ex_ante.jsonl"
    assert c_path.exists(), "Missing data/clusters.json"
    assert r_path.exists(), "Missing data/resolutions.jsonl"

    questions = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    clusters = json.loads(c_path.read_text(encoding="utf-8"))
    resolutions = [json.loads(line) for line in r_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(questions) >= 40
    assert len(clusters) >= 6

    q_by_id = {q["question_id"]: q for q in questions}
    assert len(q_by_id) == len(questions), "Duplicate question_ids found"

    checkpoints_seen = set()
    for q in questions:
        assert q["generator_model"] in PRE_2026_MODELS
        assert q["created_at"] == q["epochal_as_of"]
        assert q["created_at"] < q["resolution_date"] <= SERIES_END_DATE
        assert q["question"].strip().endswith("?")
        assert len(q["resolution_criteria"].strip()) > 10
        assert isinstance(q["source_urls"], list) and len(q["source_urls"]) >= 1
        checkpoints_seen.add(q["checkpoint"])
        if q["checkpoint"] != "t0":
            parent_id = q.get("parent_question_id")
            assert parent_id in q_by_id
            assert q_by_id[parent_id]["cluster_id"] == q["cluster_id"]

    assert "t0" in checkpoints_seen
    assert len(checkpoints_seen - {"t0"}) >= 2, "Must contain mid-series checkpoints"

    total_pairs = 0
    for c in clusters:
        c_qids = set(c["question_ids"])
        assert 4 <= len(c_qids) <= 10
        assert c_qids.issubset(q_by_id.keys())
        for pair in c["coupled_pairs"]:
            assert pair["qid_a"] in c_qids
            assert pair["qid_b"] in c_qids
            assert pair["qid_a"] != pair["qid_b"]
            assert len(pair["rationale"].strip()) > 5
            total_pairs += 1
    assert total_pairs >= 15

    r_by_id = {r["question_id"]: r for r in resolutions}
    assert set(r_by_id.keys()) == set(q_by_id.keys())
    for r in resolutions:
        assert r["resolution"] in {"YES", "NO", "AMBIGUOUS"}
        assert isinstance(r["evidence_urls"], list) and len(r["evidence_urls"]) >= 1
        assert len(r["rationale"].strip()) > 5


# ---------------------------------------------------------------------------
# 6. ComboFutureSimEnv strict temporal visibility, TimePortal routing & scoring
# ---------------------------------------------------------------------------


class _FakeEpochalClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def time_portal_search(self, query: str, as_of: str, max_results: int = 6) -> EpochalSearchResponse:
        self.calls.append((query, as_of))
        return EpochalSearchResponse(
            query=query,
            as_of=f"{as_of}T23:59:59Z",
            request_id="fake-req",
            results=[{"title": f"News as of {as_of}", "url": "https://example.com", "snippet": "ok"}],
        )


def test_env_strict_visibility_dynamic_midseries_and_scoring(tmp_path: Path) -> None:
    questions = [
        {
            "question_id": "c1-t0-01",
            "cluster_id": "c1",
            "domain": "Macro/Markets",
            "checkpoint": "t0",
            "created_at": "2025-12-31",
            "epochal_as_of": "2025-12-31",
            "resolution_date": "2026-01-03",
            "question": "Will event A happen?",
            "resolution_criteria": "YES if A happens.",
        },
        {
            "question_id": "c1-t1-01",
            "cluster_id": "c1",
            "domain": "Macro/Markets",
            "checkpoint": "t1",
            "created_at": "2026-01-02",
            "epochal_as_of": "2026-01-02",
            "resolution_date": "2026-01-04",
            "question": "Will follow-on B happen?",
            "resolution_criteria": "YES if B happens.",
            "parent_question_id": "c1-t0-01",
        },
    ]
    clusters = [
        {
            "cluster_id": "c1",
            "title": "Test Cluster",
            "domain": "Macro/Markets",
            "question_ids": ["c1-t0-01", "c1-t1-01"],
            "coupled_pairs": [
                {"qid_a": "c1-t0-01", "qid_b": "c1-t1-01", "rationale": "A drives B", "created_at": "2026-01-02"}
            ],
        }
    ]
    resolutions = [
        {"question_id": "c1-t0-01", "cluster_id": "c1", "resolution": "YES"},
        {"question_id": "c1-t1-01", "cluster_id": "c1", "resolution": "YES"},
    ]

    (tmp_path / "questions_ex_ante.jsonl").write_text(
        "\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8"
    )
    (tmp_path / "clusters.json").write_text(json.dumps(clusters), encoding="utf-8")
    (tmp_path / "resolutions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in resolutions) + "\n", encoding="utf-8"
    )

    fake_client = _FakeEpochalClient()
    env = ComboFutureSimEnv(data_dir=tmp_path, epochal_client=fake_client)

    # Day 0 (2025-12-31): only t0 question visible; mid-series t1 question MUST be hidden
    obs0 = env.observe()
    assert obs0["current_date"] == "2025-12-31"
    assert [q["question_id"] for q in obs0["open_questions"]] == ["c1-t0-01"]
    assert obs0["coupled_pairs"] == []
    assert obs0["resolved_questions"] == []

    # Forecasting hidden future question must fail
    with pytest.raises(ValueError, match="not visible yet"):
        env.submit_marginal("c1-t1-01", 0.6)

    # Search routes strictly to TimePortal at current_date
    res = env.search("macro outlook")
    assert len(res) == 1
    assert fake_client.calls == [("macro outlook", "2025-12-31")]

    env.submit_marginal("c1-t0-01", 0.8)
    env.next_day()  # 2026-01-01
    obs2 = env.next_day()  # 2026-01-02: mid-series t1 question appears dynamically!
    assert obs2["current_date"] == "2026-01-02"
    assert {q["question_id"] for q in obs2["open_questions"]} == {"c1-t0-01", "c1-t1-01"}
    assert [q["question_id"] for q in obs2["newly_opened"]] == ["c1-t1-01"]
    assert len(obs2["coupled_pairs"]) == 1

    env.submit_marginal("c1-t1-01", 0.9)
    env.submit_pair_joint("c1-t0-01", "c1-t1-01", 0.05, 0.05, 0.05, 0.85)
    env.submit_conditional("c1-t0-01", 1, "c1-t1-01", 0.95)
    before = env.score()
    assert before["marginal"]["n_questions"] == 0
    assert before["marginal"]["mean_brier"] is None
    assert before["pairwise_joint"] is before["conditional"] is None

    # Day 3 (2026-01-03): c1-t0-01 resolves; submitting to it must fail
    obs3 = env.next_day()
    partial = env.score()
    assert partial["marginal"]["n_questions"] == 1
    assert partial["marginal"]["mean_brier"] == pytest.approx(0.04)
    assert partial["pairwise_joint"] is partial["conditional"] is None
    assert [q["question_id"] for q in obs3["resolved_questions"]] == ["c1-t0-01"]
    assert obs3["resolved_questions"][0]["resolution"] == "YES"
    with pytest.raises(ValueError, match="already closed/resolved"):
        env.submit_marginal("c1-t0-01", 0.99)

    env.next_day()  # 2026-01-04: done
    assert env.done
    scores = env.score()
    assert scores["marginal"]["n_questions"] == 2
    assert scores["marginal"]["mean_brier"] < 0.05
    assert scores["pairwise_joint"]["n_pairs"] == 1
    assert scores["pairwise_joint"]["time_weighted_combinatorial_lift"] > 0.0
    assert scores["conditional"]["n_triggered"] == 1
    assert scores["conditional"]["mean_triggered_brier"] == pytest.approx(0.05**2)


def test_snapshot_date_is_stricter_than_reported_knowledge() -> None:
    from src.models import BY_NAME, MODELS
    assert len(BY_NAME) == len(MODELS)
    for model in MODELS:
        assert model.source.startswith("https://")
        if model.snapshot:
            assert not model.predates(model.snapshot)
            assert model.predates("2026-12-16")
        else:
            assert not model.predates("2026-12-16")
    for route in ("gpt-4o-2024-11-20", "openai/gpt-4o-2024-11-20"):
        for day in ("2024-01-02", "2024-11-20"):
            with pytest.raises(ValueError, match="snapshot"):
                assert_model_cutoff_before(route, day)
        assert assert_model_cutoff_before(route, "2024-11-21") == "2023-10-01"
    assert not BY_NAME["talkie-1930-13b-it"].predates("1970-01-01")
    with pytest.raises(ValueError):
        assert_pre_2026_model("anthropic/claude-sonnet-4.5")


@pytest.mark.parametrize("model,key", [
    ("gpt-4o-2024-11-20", "OPENAI_API_KEY"),
    ("openai/gpt-4o-2024-11-20", "OPENROUTER_API_KEY"),
])
def test_missing_model_key_stops_before_secret_lookup_or_request(monkeypatch, model, key):
    from src import epochal_client, generate_dataset as gen
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(epochal_client.subprocess, "check_output", lambda *a, **kw: pytest.fail("vault"))
    monkeypatch.setattr(gen.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network"))
    with pytest.raises(RuntimeError, match=key):
        gen.call_chat_llm(model, "system", "user")


def test_refuse_unexpected_model_before_using_its_questions(monkeypatch) -> None:
    from io import BytesIO
    from src import generate_dataset as gen
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(gen.urllib.request, "urlopen", lambda *a, **kw: BytesIO(b'{"model":"different"}'))
    with pytest.raises(ValueError, match="different"):
        gen.call_chat_llm("gpt-4o-2024-11-20", "system", "user")
