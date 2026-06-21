"""Calibration set selection strategies.

The calibration set is the small set of items you embed with BOTH models
to learn the alignment. Choosing it well reduces how many dual-embeddings
you need.
"""

import numpy as np
from numpy.typing import NDArray


def select_calibration_set(
    embeddings: NDArray,
    n: int,
    strategy: str = "diverse",
    seed: int = 42,
) -> NDArray:
    """Select indices for the calibration set.

    Args:
        embeddings: (N, d) embedding matrix from either model.
        n: number of calibration points.
        strategy: 'random', 'diverse' (farthest-point), or 'boundary'
                  (cluster-boundary).
        seed: random seed for reproducibility.

    Returns:
        (n,) integer array of selected indices.
    """
    rng = np.random.RandomState(seed)
    N = embeddings.shape[0]

    if n >= N:
        return np.arange(N)

    if strategy == "random":
        return rng.choice(N, size=n, replace=False)
    elif strategy == "diverse":
        return _farthest_point_sampling(embeddings, n, rng)
    elif strategy == "boundary":
        return _boundary_sampling(embeddings, n, rng)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def _farthest_point_sampling(
    embeddings: NDArray, n: int, rng: np.random.RandomState
) -> NDArray:
    """Greedy farthest-point sampling for maximum spatial coverage."""
    N = embeddings.shape[0]
    selected = [rng.randint(N)]
    min_dists = np.full(N, np.inf)

    for _ in range(n - 1):
        last = embeddings[selected[-1]]
        dists_to_last = np.linalg.norm(embeddings - last, axis=1)
        np.minimum(min_dists, dists_to_last, out=min_dists)
        min_dists[selected] = -1
        selected.append(int(np.argmax(min_dists)))

    return np.array(selected)


def _boundary_sampling(
    embeddings: NDArray, n: int, rng: np.random.RandomState
) -> NDArray:
    """Select points near cluster boundaries.

    Points near cluster boundaries are most informative for alignment
    because they constrain the transformation in the regions where
    errors cause the most retrieval damage.
    """
    from sklearn.cluster import MiniBatchKMeans

    n_clusters = min(max(n // 3, 2), embeddings.shape[0] // 5)

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=rng.randint(2**31), n_init=3
    )
    labels = kmeans.fit_predict(embeddings)
    centers = kmeans.cluster_centers_

    boundary_scores = np.zeros(embeddings.shape[0])
    for i in range(embeddings.shape[0]):
        own_dist = np.linalg.norm(embeddings[i] - centers[labels[i]])
        other_dists = [
            np.linalg.norm(embeddings[i] - centers[j])
            for j in range(n_clusters)
            if j != labels[i]
        ]
        if other_dists:
            nearest_other = min(other_dists)
            boundary_scores[i] = own_dist / nearest_other if nearest_other > 0 else 0

    top_indices = np.argsort(boundary_scores)[::-1]
    n_boundary = int(0.7 * n)
    n_random = n - n_boundary

    selected = list(top_indices[:n_boundary])
    remaining = list(set(range(embeddings.shape[0])) - set(selected))
    if n_random > 0 and remaining:
        picks = rng.choice(remaining, size=min(n_random, len(remaining)), replace=False)
        selected.extend(picks.tolist())

    return np.array(selected[:n])
