"""Uncertainty estimates for pair consistency and paired model comparisons.

Wilson intervals are preferred for binary scores. Pair outcomes from the same
matter share documents, so intervals and paired tests treat the matter as the
cluster. Design-effect adjustment widens the Wilson interval when outcomes
inside a matter agree more than chance.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable


Z95 = 1.959963984540054


def wilson_interval(successes: float, n: float, z: float = Z95) -> dict:
    """Wilson score interval for a binomial proportion.

    `successes` and `n` may be effective counts after clustering.
    """
    if n is None or n <= 0:
        return {
            "low": None,
            "high": None,
            "n": 0,
            "successes": 0,
            "z": z,
            "method": "wilson",
        }
    successes = min(max(float(successes), 0.0), float(n))
    n = float(n)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / n) + z2 / (4.0 * n * n))) / denom
    return {
        "low": max(0.0, centre - margin),
        "high": min(1.0, centre + margin),
        "n": n,
        "successes": successes,
        "z": z,
        "method": "wilson",
    }


def _icc_binary(clusters: list[list[bool]]) -> float:
    """One-way ANOVA ICC for binary cluster outcomes, floored at 0."""
    sizes = [len(c) for c in clusters if c]
    k = len(sizes)
    n = sum(sizes)
    if k < 2 or n <= k:
        return 0.0
    flat = [1.0 if v else 0.0 for c in clusters for v in c]
    p = sum(flat) / n
    msb_num = 0.0
    msw_num = 0.0
    for cluster in clusters:
        if not cluster:
            continue
        vals = [1.0 if v else 0.0 for v in cluster]
        pi = sum(vals) / len(vals)
        msb_num += len(vals) * (pi - p) ** 2
        msw_num += sum((v - pi) ** 2 for v in vals)
    msb = msb_num / (k - 1)
    msw = msw_num / (n - k) if n > k else 0.0
    m0 = (n - sum(s * s for s in sizes) / n) / (k - 1)
    denom = msb + (m0 - 1.0) * msw
    if denom <= 0:
        return 0.0
    return max(0.0, (msb - msw) / denom)


def clustered_wilson(
    outcomes: Iterable[tuple[bool, str | None]],
    z: float = Z95,
) -> dict:
    """Wilson interval for pair consistency, clustered by matter.

    Each item is `(success, cluster_id)`. Missing cluster ids are treated as
    their own cluster, which recovers the unclustered Wilson interval.
    """
    grouped: dict[str, list[bool]] = defaultdict(list)
    anonymous = 0
    n = 0
    successes = 0
    for success, cluster in outcomes:
        n += 1
        successes += int(bool(success))
        if cluster:
            grouped[str(cluster)].append(bool(success))
        else:
            anonymous += 1
            grouped[f"_anon_{anonymous}"].append(bool(success))
    if n == 0:
        empty = wilson_interval(0, 0, z=z)
        empty.update({"clustered": True, "n_clusters": 0, "deff": 1.0, "icc": 0.0, "n_eff": 0})
        return empty
    clusters = list(grouped.values())
    icc = _icc_binary(clusters)
    mean_size = n / max(1, len(clusters))
    deff = 1.0 + (mean_size - 1.0) * icc
    deff = max(1.0, deff)
    n_eff = n / deff
    successes_eff = (successes / n) * n_eff
    interval = wilson_interval(successes_eff, n_eff, z=z)
    interval.update({
        "clustered": True,
        "cluster": "matter",
        "n_clusters": len(clusters),
        "n_pairs": n,
        "deff": deff,
        "icc": icc,
        "n_eff": n_eff,
        "point": successes / n,
        "method": "wilson_clustered",
    })
    return interval


def binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value."""
    if n <= 0:
        return 1.0
    k = min(max(int(k), 0), int(n))
    # Sum probabilities at least as extreme as k under Binomial(n, p).
    def pmf(i: int) -> float:
        return math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))

    observed = pmf(k)
    total = 0.0
    for i in range(n + 1):
        prob = pmf(i)
        if prob <= observed + 1e-15:
            total += prob
    return min(1.0, total)


def exact_mcnemar(wins: int, losses: int) -> dict:
    """Exact McNemar / sign test on discordant paired outcomes."""
    wins = int(wins)
    losses = int(losses)
    n = wins + losses
    p_value = binom_two_sided(wins, n, 0.5) if n else 1.0
    if n == 0 or wins == losses:
        outcome = "tied"
    elif wins > losses:
        outcome = "win"
    else:
        outcome = "loss"
    return {
        "test": "exact_mcnemar",
        "wins": wins,
        "losses": losses,
        "n_discordant": n,
        "p_value": p_value,
        "outcome": outcome,
    }


def clustered_paired_test(
    pair_rows: list[dict],
    *,
    cluster_key: str = "matter",
    alpha: float = 0.05,
) -> dict:
    """Paired test on discordant pairs, clustered by matter.

    Each row is `{pair, matter, a_win}` where `a_win` is True if A succeeded
    and B failed, False if B succeeded and A failed. Concordant pairs are
    omitted by the caller. Matters vote by the sign of (wins - losses);
    tied matters are dropped. The exact sign test is then run on matter votes.
    If no matter ids are present, the test falls back to pair-level McNemar.
    """
    if not pair_rows:
        result = exact_mcnemar(0, 0)
        result.update({
            "clustered": True,
            "cluster": cluster_key,
            "alpha": alpha,
            "significant": False,
            "n_clusters": 0,
            "pair_wins": 0,
            "pair_losses": 0,
        })
        return result
    has_cluster = any(row.get(cluster_key) for row in pair_rows)
    pair_wins = sum(1 for row in pair_rows if row.get("a_win"))
    pair_losses = sum(1 for row in pair_rows if not row.get("a_win"))
    if not has_cluster:
        result = exact_mcnemar(pair_wins, pair_losses)
        result.update({
            "clustered": False,
            "cluster": None,
            "alpha": alpha,
            "significant": result["p_value"] < alpha and result["outcome"] != "tied",
            "n_clusters": pair_wins + pair_losses,
            "pair_wins": pair_wins,
            "pair_losses": pair_losses,
        })
        return result
    votes: dict[str, list[bool]] = defaultdict(list)
    for row in pair_rows:
        cluster = str(row.get(cluster_key) or row.get("pair") or "")
        votes[cluster].append(bool(row.get("a_win")))
    wins = losses = ties = 0
    cluster_votes = []
    for cluster, vals in sorted(votes.items()):
        w = sum(vals)
        l = len(vals) - w
        if w > l:
            wins += 1
            cluster_votes.append({"cluster": cluster, "winner": "a", "wins": w, "losses": l})
        elif l > w:
            losses += 1
            cluster_votes.append({"cluster": cluster, "winner": "b", "wins": w, "losses": l})
        else:
            ties += 1
            cluster_votes.append({"cluster": cluster, "winner": "tie", "wins": w, "losses": l})
    result = exact_mcnemar(wins, losses)
    result.update({
        "test": "clustered_sign",
        "clustered": True,
        "cluster": cluster_key,
        "alpha": alpha,
        "significant": result["p_value"] < alpha and result["outcome"] != "tied",
        "n_clusters": wins + losses + ties,
        "cluster_ties": ties,
        "cluster_votes": cluster_votes,
        "pair_wins": pair_wins,
        "pair_losses": pair_losses,
    })
    return result


def interval_verdict(
    score: float | None,
    interval: dict | None,
    baseline: float | None,
    threshold: float | None = None,
) -> str:
    """PASS / FAIL / INCONCLUSIVE against a pinned baseline and optional floor.

    FAIL when the interval lies entirely below the baseline or threshold.
    INCONCLUSIVE when the point estimate dropped but the interval still
    overlaps the reference. PASS otherwise.
    """
    if score is None:
        return "FAIL"
    low = None if not interval else interval.get("low")
    high = None if not interval else interval.get("high")

    def below(reference: float) -> str | None:
        if high is not None and high < reference:
            return "FAIL"
        if score < reference:
            # No interval: a point drop is a fail. With an interval, a drop
            # whose upper bound still reaches the reference is inconclusive.
            if high is None:
                return "FAIL"
            if high >= reference:
                return "INCONCLUSIVE"
            return "FAIL"
        return None

    outcomes = []
    if threshold is not None:
        hit = below(float(threshold))
        if hit:
            outcomes.append(hit)
    if baseline is not None:
        hit = below(float(baseline))
        if hit:
            outcomes.append(hit)
    if "FAIL" in outcomes:
        return "FAIL"
    if "INCONCLUSIVE" in outcomes:
        return "INCONCLUSIVE"
    return "PASS"
