"""Reciprocal Rank Fusion (RRF): merge several rankings into one (Session 10).

The vector branch scores by cosine distance (lower = better, bounded) and the
lexical branch by ``ts_rank`` (higher = better, unbounded, distribution changes
per query). Those scores are not comparable, and normalising them onto a shared
scale has to be recalibrated as queries change. RRF avoids the problem: it ignores
the scores and only uses each document's POSITION in each ranking.

    rrf_score(d) = sum over rankings i of 1 / (k + rank_i(d))      (rank starts at 1)

A document ranked well by BOTH branches beats one that only a single branch puts
first: with k=60, 2nd + 5th gives 1/62 + 1/65 ~= 0.0315, while 1st in only one
branch gives 1/61 ~= 0.0164. RRF rewards consensus.

``k`` is the only knob. A small k makes the top positions dominate (1/1 vs 1/2 is
a big gap); a large k flattens the curve so all positions count more evenly. 60
comes from the original paper (Cormack, Clarke & Buettcher, SIGIR 2009) and is
robust across domains, so it is the default (``RRF_K`` setting).

Pure and synchronous: no I/O, trivially unit-testable. It takes a list of
rankings rather than exactly two, so the same function will fuse any number of
parallel searches later (e.g. one per expanded query).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TypeVar

DEFAULT_RRF_K = 60

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[T, float]]:
    """Fuse several best-first rankings of ids into a single ranking.

    Parameters
    ----------
    rankings:
        One sequence of ids per source, each ordered best -> worst. An empty
        ranking (a branch that found nothing) simply contributes nothing. If an
        id appears twice in the same ranking only its best position counts.
    k:
        Smoothing constant, must be >= 1.

    Returns
    -------
    list[tuple[id, float]]
        ``(id, rrf_score)`` sorted by score descending. Ties are broken by the
        order in which ids were first seen (earlier rankings first), so the
        output is deterministic and, on a tie, the first source wins.
    """
    if k < 1:
        raise ValueError("RRF smoothing constant k must be >= 1")

    scores: dict[T, float] = {}  # dicts keep insertion order -> stable tie-break
    for ranking in rankings:
        seen: set[T] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)

    # sorted() is stable: equal scores keep their first-seen order.
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
