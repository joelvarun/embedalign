"""Embedding space alignment algorithms.

Three alignment strategies with increasing expressiveness:
- ProcrustesAligner: orthogonal (rotation/reflection only)
- ScaledProcrustesAligner: rotation + isotropic scaling
- AffineAligner: full linear transformation + bias
"""

import numpy as np
from numpy.typing import NDArray


class ProcrustesAligner:
    """Orthogonal Procrustes alignment.

    Finds the optimal orthogonal matrix R minimizing ||AR - B||_F
    where A is the source calibration matrix and B is the target.
    Preserves distances and angles in the embedding space.
    """

    def __init__(self):
        self.R: NDArray | None = None
        self._source_mean: NDArray | None = None
        self._target_mean: NDArray | None = None

    def fit(self, source: NDArray, target: NDArray) -> "ProcrustesAligner":
        """Learn the alignment from paired calibration embeddings.

        Args:
            source: (n, d) source model embeddings for calibration pairs.
            target: (n, d) corresponding target model embeddings.

        Returns:
            self, fitted.
        """
        if source.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: source {source.shape} vs target {target.shape}"
            )

        self._source_mean = source.mean(axis=0)
        self._target_mean = target.mean(axis=0)

        source_c = source - self._source_mean
        target_c = target - self._target_mean

        M = source_c.T @ target_c
        U, _, Vt = np.linalg.svd(M)

        # Ensure proper rotation (det = +1), not reflection
        d = np.sign(np.linalg.det(U @ Vt))
        D = np.diag([1.0] * (U.shape[1] - 1) + [d])
        self.R = U @ D @ Vt

        return self

    def transform(self, vectors: NDArray) -> NDArray:
        """Apply the learned alignment to source embeddings.

        Args:
            vectors: (m, d) source model embeddings to align.

        Returns:
            (m, d) aligned embeddings in the target space.
        """
        if self.R is None:
            raise RuntimeError("Call fit() before transform().")
        centered = vectors - self._source_mean
        return centered @ self.R + self._target_mean

    def fit_transform(self, source: NDArray, target: NDArray) -> NDArray:
        """Fit on calibration pairs and transform source in one step."""
        self.fit(source, target)
        return self.transform(source)

    def residual(self, source: NDArray, target: NDArray) -> float:
        """Frobenius norm of the alignment residual on given pairs."""
        aligned = self.transform(source)
        return float(np.linalg.norm(aligned - target, "fro"))

    def confidence(
        self, source: NDArray, target_index: NDArray, k: int = 5
    ) -> NDArray:
        """Per-vector alignment confidence scores.

        For each aligned vector, measures how tightly its k nearest
        neighbors cluster in the target space. Tight clustering means
        the vector landed in a well-populated region, so the alignment
        is likely correct.

        Args:
            source: (m, d) source embeddings to score.
            target_index: (n, d) full target embedding index.
            k: neighbor count for the consistency check.

        Returns:
            (m,) confidence scores in [0, 1].
        """
        aligned = self.transform(source)
        m = aligned.shape[0]
        confidences = np.zeros(m)

        for i in range(m):
            dists = np.linalg.norm(target_index - aligned[i], axis=1)
            nn_dists = np.sort(dists)[:k]
            confidences[i] = np.exp(-nn_dists.mean())

        if confidences.max() > 0:
            confidences /= confidences.max()

        return confidences


class ScaledProcrustesAligner(ProcrustesAligner):
    """Procrustes alignment with isotropic scaling.

    Finds optimal rotation R and scalar s minimizing ||s(AR) - B||_F.
    Useful when two embedding models produce vectors at different magnitudes.
    """

    def __init__(self):
        super().__init__()
        self.scale: float = 1.0

    def fit(self, source: NDArray, target: NDArray) -> "ScaledProcrustesAligner":
        if source.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: source {source.shape} vs target {target.shape}"
            )

        self._source_mean = source.mean(axis=0)
        self._target_mean = target.mean(axis=0)

        source_c = source - self._source_mean
        target_c = target - self._target_mean

        M = source_c.T @ target_c
        U, S, Vt = np.linalg.svd(M)

        d = np.sign(np.linalg.det(U @ Vt))
        D = np.diag([1.0] * (U.shape[1] - 1) + [d])
        self.R = U @ D @ Vt

        source_var = np.sum(source_c ** 2)
        if source_var > 0:
            S_corrected = S.copy()
            S_corrected[-1] *= d
            self.scale = float(np.sum(S_corrected) / source_var)
        else:
            self.scale = 1.0

        return self

    def transform(self, vectors: NDArray) -> NDArray:
        if self.R is None:
            raise RuntimeError("Call fit() before transform().")
        centered = vectors - self._source_mean
        return self.scale * (centered @ self.R) + self._target_mean


class AffineAligner:
    """Full affine alignment via regularized least squares.

    Learns W and b minimizing ||AW + b - B||_F + lambda * ||W||_F^2.
    More expressive than Procrustes but requires more calibration data
    to avoid overfitting. Supports cross-dimensional alignment (d_s != d_t).
    """

    def __init__(self, regularization: float = 1e-4):
        self.W: NDArray | None = None
        self.b: NDArray | None = None
        self.regularization = regularization

    def fit(self, source: NDArray, target: NDArray) -> "AffineAligner":
        n, d_s = source.shape

        source_aug = np.hstack([source, np.ones((n, 1))])

        AtA = source_aug.T @ source_aug
        AtA += self.regularization * np.eye(d_s + 1)
        AtB = source_aug.T @ target

        params = np.linalg.solve(AtA, AtB)

        self.W = params[:d_s]
        self.b = params[d_s]

        return self

    def transform(self, vectors: NDArray) -> NDArray:
        if self.W is None:
            raise RuntimeError("Call fit() before transform().")
        return vectors @ self.W + self.b

    def fit_transform(self, source: NDArray, target: NDArray) -> NDArray:
        self.fit(source, target)
        return self.transform(source)
