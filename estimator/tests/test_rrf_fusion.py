"""Unit tests for Reciprocal Rank Fusion (Session 10). Pure function, no I/O."""

from __future__ import annotations

import pytest

from app.generation.rag.retrieval.fusion import reciprocal_rank_fusion


def test_score_is_sum_of_reciprocal_ranks_starting_at_one():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_consensus_beats_a_single_first_place():
    # The article's example: 2nd + 5th (~0.0315) beats 1st in only one (~0.0164).
    vector = ["solo_winner", "consensus", "x1", "x2", "x3"]
    lexical = ["y1", "y2", "y3", "y4", "consensus"]
    ranking = [item for item, _ in reciprocal_rank_fusion([vector, lexical], k=60)]
    assert ranking[0] == "consensus"
    assert ranking.index("consensus") < ranking.index("solo_winner")


def test_empty_branch_contributes_nothing():
    assert reciprocal_rank_fusion([["a", "b"], []]) == reciprocal_rank_fusion([["a", "b"]])
    assert reciprocal_rank_fusion([[], []]) == []


def test_duplicate_in_one_ranking_counts_once_at_best_position():
    fused = dict(reciprocal_rank_fusion([["a", "b", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)


def test_ties_keep_first_seen_order_deterministically():
    # Same position in different rankings -> equal scores; first source wins.
    ranking = [item for item, _ in reciprocal_rank_fusion([["v"], ["l"]], k=60)]
    assert ranking == ["v", "l"]


def test_small_k_lets_the_top_dominate_large_k_flattens():
    a_top_once = [["a", "x"], ["y", "z", "w", "b"]]
    b_twice_mid = [["a", "b"], ["y", "b"]]
    # Small k: being 1st somewhere is worth a lot.
    assert reciprocal_rank_fusion(a_top_once, k=1)[0][0] == "a"
    # b appears twice at rank 2 -> wins over a single 1st place at k=60.
    assert reciprocal_rank_fusion(b_twice_mid, k=60)[0][0] == "b"


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
