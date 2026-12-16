"""Leak-free daily simulation environment for combinatorial forecasting."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.epochal_client import EpochalClient
from src.scoring import (
    aggregate_called_off_conditional_brier,
    brier_score,
    brier_skill_score,
    combinatorial_lift,
    independent_joint,
    log_score,
    pairwise_joint_brier,
    time_weighted_score,
)


class ComboFutureSimEnv:
    """Daily step environment with strict ex-ante visibility and Time Portal search.

    Visibility invariant:
    - A question is hidden until `created_at <= current_date` (mid-series questions
      appear dynamically on their `created_at` date).
    - Forecasts are accepted ONLY while `created_at <= current_date < resolution_date`.
    - Ground-truth resolutions are hidden until `current_date >= resolution_date`.
    - `search(query)` routes exclusively to Epochal Time Portal with
      `Accept-Datetime = <current_date>T23:59:59Z`.
    """

    def __init__(
        self,
        data_dir: str | Path = "data",
        epochal_client: EpochalClient | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self._epochal_client = epochal_client

        q_path = self.data_dir / "questions_ex_ante.jsonl"
        c_path = self.data_dir / "clusters.json"
        r_path = self.data_dir / "resolutions.jsonl"

        self.questions: dict[str, dict[str, Any]] = {}
        with q_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    self.questions[q["question_id"]] = q

        with c_path.open("r", encoding="utf-8") as f:
            self.clusters: list[dict[str, Any]] = json.load(f)

        self.resolutions: dict[str, dict[str, Any]] = {}
        if r_path.exists():
            with r_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.resolutions[r["question_id"]] = r

        if not self.questions:
            raise ValueError(f"No questions found in {q_path}")

        min_created = min(q["created_at"] for q in self.questions.values())
        max_resolved = max(q["resolution_date"] for q in self.questions.values())
        self.start_date = date.fromisoformat(start_date or min_created)
        replay_ends = {q.get("replay_end") for q in self.questions.values()}
        if len(replay_ends) != 1:
            raise ValueError("Inconsistent replay boundaries")
        self.end_date = date.fromisoformat(end_date or replay_ends.pop() or max_resolved)
        self.current_date = self.start_date

        # Recorded forecasts
        self.marginal_history: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self.pair_joint_history: dict[tuple[str, str], list[tuple[str, dict[tuple[int, int], float]]]] = defaultdict(list)
        self.conditional_history: dict[tuple[str, int, str], list[tuple[str, float]]] = defaultdict(list)

    @property
    def done(self) -> bool:
        return self.current_date >= self.end_date

    def _cur_iso(self) -> str:
        return self.current_date.isoformat()

    def _is_open(self, q: dict[str, Any]) -> bool:
        cur = self._cur_iso()
        return q["created_at"] <= cur < q["resolution_date"]

    def _is_resolved(self, q: dict[str, Any]) -> bool:
        return q["resolution_date"] <= self._cur_iso()

    def _public_question(self, q: dict[str, Any]) -> dict[str, Any]:
        return {
            "question_id": q["question_id"],
            "cluster_id": q["cluster_id"],
            "domain": q["domain"],
            "checkpoint": q["checkpoint"],
            "created_at": q["created_at"],
            "resolution_date": q["resolution_date"],
            "question": q["question"],
            "resolution_criteria": q["resolution_criteria"],
            "parent_question_id": q.get("parent_question_id"),
        }

    def observe(self) -> dict[str, Any]:
        """Return strictly time-gated world state on `current_date`."""
        cur = self._cur_iso()
        open_qs = []
        newly_opened = []
        resolved_qs = []
        visible_ids: set[str] = set()

        for q in self.questions.values():
            if q["created_at"] > cur:
                continue  # Future mid-series question: strictly hidden
            visible_ids.add(q["question_id"])
            pub = self._public_question(q)
            if self._is_open(q):
                open_qs.append(pub)
                if q["created_at"] == cur:
                    newly_opened.append(pub)
            elif self._is_resolved(q):
                res = self.resolutions.get(q["question_id"])
                pub["resolution"] = res["resolution"] if res else None
                resolved_qs.append(pub)

        visible_pairs = []
        visible_clusters = []
        for c in self.clusters:
            c_visible_qids = [qid for qid in c["question_ids"] if qid in visible_ids]
            c_pairs = [
                p
                for p in c["coupled_pairs"]
                if p["qid_a"] in visible_ids and p["qid_b"] in visible_ids
            ]
            if c_visible_qids:
                visible_clusters.append(
                    {
                        "cluster_id": c["cluster_id"],
                        "title": c["title"],
                        "domain": c["domain"],
                        "question_ids": c_visible_qids,
                        "coupled_pairs": c_pairs,
                    }
                )
                visible_pairs.extend(c_pairs)

        return {
            "current_date": cur,
            "done": self.done,
            "open_questions": open_qs,
            "newly_opened": newly_opened,
            "resolved_questions": resolved_qs,
            "clusters": visible_clusters,
            "coupled_pairs": visible_pairs,
        }

    def search(self, query: str, max_results: int = 6) -> list[dict[str, Any]]:
        """Time-gated news search strictly routed to Epochal Time Portal at `current_date`."""
        if self._epochal_client is None:
            self._epochal_client = EpochalClient()
        resp = self._epochal_client.time_portal_search(
            query=query,
            as_of=self._cur_iso(),
            max_results=max_results,
        )
        return resp.results

    def _require_open(self, qid: str) -> dict[str, Any]:
        if qid not in self.questions:
            raise KeyError(f"Unknown question_id: {qid!r}")
        q = self.questions[qid]
        cur = self._cur_iso()
        if cur < q["created_at"]:
            raise ValueError(
                f"Question {qid!r} is not visible yet on {cur} (created_at={q['created_at']})"
            )
        if cur >= q["resolution_date"]:
            raise ValueError(
                f"Question {qid!r} is already closed/resolved on {cur} (resolution_date={q['resolution_date']})"
            )
        return q

    def submit_marginal(self, qid: str, p_yes: float) -> None:
        """Submit marginal probability P(Y=1) for an open question on `current_date`."""
        self._require_open(qid)
        if not (0.0 <= p_yes <= 1.0):
            raise ValueError(f"p_yes must be in [0, 1], got {p_yes}")
        self.marginal_history[qid].append((self._cur_iso(), float(p_yes)))

    def submit_pair_joint(
        self,
        qid_a: str,
        qid_b: str,
        p_00: float,
        p_01: float,
        p_10: float,
        p_11: float,
    ) -> None:
        """Submit a 4-state joint distribution over (Y_A, Y_B) on `current_date`."""
        self._require_open(qid_a)
        self._require_open(qid_b)
        if qid_a == qid_b:
            raise ValueError("qid_a and qid_b must be distinct")
        vals = (float(p_00), float(p_01), float(p_10), float(p_11))
        if any(not (0.0 <= v <= 1.0) for v in vals):
            raise ValueError(f"Joint probabilities must be in [0, 1], got {vals}")
        if abs(sum(vals) - 1.0) > 1e-6:
            raise ValueError(f"Joint probabilities must sum to 1, got {sum(vals)}")
        dist = {
            (0, 0): vals[0],
            (0, 1): vals[1],
            (1, 0): vals[2],
            (1, 1): vals[3],
        }
        self.pair_joint_history[(qid_a, qid_b)].append((self._cur_iso(), dist))

    def submit_conditional(
        self,
        qid_a: str,
        val_a: int,
        qid_b: str,
        p_yes: float,
    ) -> None:
        """Submit conditional forecast P(Y_B=1 | Y_A=val_a) on `current_date`."""
        self._require_open(qid_a)
        self._require_open(qid_b)
        if val_a not in (0, 1):
            raise ValueError(f"val_a must be 0 or 1, got {val_a}")
        if not (0.0 <= p_yes <= 1.0):
            raise ValueError(f"p_yes must be in [0, 1], got {p_yes}")
        self.conditional_history[(qid_a, int(val_a), qid_b)].append(
            (self._cur_iso(), float(p_yes))
        )

    def next_day(self) -> dict[str, Any]:
        """Advance simulation clock by one calendar day and return the new observation."""
        if not self.done:
            self.current_date += timedelta(days=1)
        return self.observe()

    def _binary_outcome(self, qid: str) -> int | None:
        # Scoring must reveal no more information than observe(), even if
        # the entire answer key is already available to the replay host.
        if not self._is_resolved(self.questions[qid]):
            return None
        res = self.resolutions.get(qid)
        if not res:
            return None
        if res["resolution"] == "YES":
            return 1
        if res["resolution"] == "NO":
            return 0
        return None  # AMBIGUOUS

    def score(self) -> dict[str, Any]:
        """Score only public outcomes. Joint forecasts require both outcomes."""
        # 1. Marginal time-weighted Brier & log score
        marginal_briers: dict[str, float] = {}
        marginal_logs: dict[str, float] = {}
        for qid, history in self.marginal_history.items():
            y = self._binary_outcome(qid)
            if y is None:
                continue
            q = self.questions[qid]
            dated_b = [(d, brier_score(p, y)) for d, p in history]
            dated_l = [(d, log_score(p, y)) for d, p in history]
            marginal_briers[qid] = time_weighted_score(dated_b, q["created_at"], q["resolution_date"])
            marginal_logs[qid] = time_weighted_score(dated_l, q["created_at"], q["resolution_date"])

        mean_brier = (
            sum(marginal_briers.values()) / len(marginal_briers) if marginal_briers else None
        )
        mean_log = sum(marginal_logs.values()) / len(marginal_logs) if marginal_logs else None

        # 2. Pairwise joint Brier & combinatorial lift (using latest ex-ante joint per pair,
        #    plus time-weighted pairwise Brier over the shared open window)
        tw_joint_scores: list[float] = []
        tw_ind_scores: list[float] = []
        latest_joints: list[dict[tuple[int, int], float]] = []
        latest_marginals: list[tuple[float, float]] = []
        pair_outcomes: list[tuple[int, int]] = []

        for (qa, qb), history in self.pair_joint_history.items():
            ya, yb = self._binary_outcome(qa), self._binary_outcome(qb)
            if ya is None or yb is None:
                continue
            q_a, q_b = self.questions[qa], self.questions[qb]
            shared_start = max(q_a["created_at"], q_b["created_at"])
            shared_end = min(q_a["resolution_date"], q_b["resolution_date"])
            if shared_start >= shared_end:
                continue

            dated_jb = [(d, pairwise_joint_brier(dist, ya, yb)) for d, dist in history]
            dated_ib = []
            for d, dist in history:
                pa = dist[(1, 0)] + dist[(1, 1)]
                pb = dist[(0, 1)] + dist[(1, 1)]
                dated_ib.append((d, pairwise_joint_brier(independent_joint(pa, pb), ya, yb)))

            tw_joint_scores.append(time_weighted_score(dated_jb, shared_start, shared_end))
            tw_ind_scores.append(time_weighted_score(dated_ib, shared_start, shared_end))

            last_dist = history[-1][1]
            latest_joints.append(last_dist)
            latest_marginals.append((last_dist[(1, 0)] + last_dist[(1, 1)], last_dist[(0, 1)] + last_dist[(1, 1)]))
            pair_outcomes.append((ya, yb))

        pair_metrics: dict[str, float | int] | None = None
        if pair_outcomes:
            lift = combinatorial_lift(latest_joints, latest_marginals, pair_outcomes)
            tw_j = sum(tw_joint_scores) / len(tw_joint_scores)
            tw_i = sum(tw_ind_scores) / len(tw_ind_scores)
            pair_metrics = {
                "n_pairs": len(pair_outcomes),
                "time_weighted_joint_brier": tw_j,
                "time_weighted_independent_brier": tw_i,
                "time_weighted_combinatorial_lift": brier_skill_score(tw_j, 0.75) - brier_skill_score(tw_i, 0.75),
                "latest_combinatorial_lift": lift["combinatorial_lift"],
            }

        # 3. Called-off conditional Brier
        cond_forecasts: list[float] = []
        cond_ya: list[int] = []
        cond_yb: list[int] = []
        for (qa, val_a, qb), history in self.conditional_history.items():
            ya, yb = self._binary_outcome(qa), self._binary_outcome(qb)
            if ya is None or yb is None:
                continue
            # Normalize condition_value == 1 by mapping (ya == val_a) -> 1 else 0
            cond_forecasts.append(history[-1][1])
            cond_ya.append(1 if ya == val_a else 0)
            cond_yb.append(yb)

        cond_metrics = (
            aggregate_called_off_conditional_brier(cond_forecasts, cond_ya, cond_yb, condition_value=1)
            if cond_forecasts
            else None
        )

        return {
            "marginal": {
                "n_questions": len(marginal_briers),
                "mean_brier": mean_brier,
                "mean_log_score": mean_log,
                "bss_vs_uniform": brier_skill_score(mean_brier, 0.25) if mean_brier is not None else None,
            },
            "pairwise_joint": pair_metrics,
            "conditional": cond_metrics,
        }
