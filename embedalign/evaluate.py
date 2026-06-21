"""Retrieval quality evaluation for embedding alignment."""

import numpy as np
from numpy.typing import NDArray


def _pairwise_distances(queries: NDArray, index: NDArray) -> NDArray:
    """Efficient L2 distance computation between query and index matrices."""
    q_sq = np.sum(queries ** 2, axis=1, keepdims=True)
    i_sq = np.sum(index ** 2, axis=1, keepdims=True).T
    cross = queries @ index.T
    dists = q_sq + i_sq - 2 * cross
    np.maximum(dists, 0, out=dists)
    return np.sqrt(dists)


def recall_at_k(
    queries: NDArray,
    index: NDArray,
    ground_truth_ids: NDArray,
    k: int = 10,
) -> float:
    """Recall@k: fraction of queries whose true match appears in top-k results.

    Args:
        queries: (m, d) query vectors.
        index: (n, d) index vectors to search against.
        ground_truth_ids: (m,) index of the true match for each query.
        k: cutoff depth.

    Returns:
        Recall score in [0, 1].
    """
    dists = _pairwise_distances(queries, index)
    top_k = np.argsort(dists, axis=1)[:, :k]

    hits = sum(1 for i, gt in enumerate(ground_truth_ids) if gt in top_k[i])
    return hits / len(ground_truth_ids)


def mean_reciprocal_rank(
    queries: NDArray,
    index: NDArray,
    ground_truth_ids: NDArray,
) -> float:
    """Mean Reciprocal Rank across all queries.

    Args:
        queries: (m, d) query vectors.
        index: (n, d) index vectors.
        ground_truth_ids: (m,) true match indices.

    Returns:
        MRR in (0, 1].
    """
    dists = _pairwise_distances(queries, index)
    rankings = np.argsort(dists, axis=1)

    rr_sum = 0.0
    for i, gt in enumerate(ground_truth_ids):
        rank = int(np.where(rankings[i] == gt)[0][0]) + 1
        rr_sum += 1.0 / rank

    return rr_sum / len(ground_truth_ids)


def alignment_report(
    source_queries: NDArray,
    aligned_queries: NDArray,
    target_index: NDArray,
    ground_truth_ids: NDArray,
    ks: list[int] | None = None,
) -> dict:
    """Full before/after alignment quality report.

    Compares retrieval with raw source queries (before) against
    aligned queries (after) on the target index.

    Returns:
        dict with 'before', 'after', and 'improvement' sub-dicts
        containing recall@k and MRR values.
    """
    if ks is None:
        ks = [1, 5, 10, 20]

    report: dict = {"before": {}, "after": {}, "improvement": {}}

    for k in ks:
        b = recall_at_k(source_queries, target_index, ground_truth_ids, k)
        a = recall_at_k(aligned_queries, target_index, ground_truth_ids, k)
        report["before"][f"recall@{k}"] = b
        report["after"][f"recall@{k}"] = a
        report["improvement"][f"recall@{k}"] = a - b

    b_mrr = mean_reciprocal_rank(source_queries, target_index, ground_truth_ids)
    a_mrr = mean_reciprocal_rank(aligned_queries, target_index, ground_truth_ids)
    report["before"]["mrr"] = b_mrr
    report["after"]["mrr"] = a_mrr
    report["improvement"]["mrr"] = a_mrr - b_mrr

    return report
