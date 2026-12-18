import numpy as np


def ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    result = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    result[rows, order] = np.arange(scores.shape[1])[None, :]

    return result


def reciprocal_rank_fusion(
    matrices: list[np.ndarray],
    weights: list[float] | None = None,
    k: int = 60,
) -> np.ndarray:
    weights = weights or [1.0] * len(matrices)
    fused = np.zeros_like(matrices[0], dtype=np.float64)

    for matrix, weight in zip(matrices, weights, strict=True):
        fused += weight / (k + 1 + ranks(matrix))

    return fused


def minmax(scores: np.ndarray) -> np.ndarray:
    low = scores.min(axis=1, keepdims=True)
    high = scores.max(axis=1, keepdims=True)

    return (scores - low) / np.maximum(high - low, 1e-12)


def weighted_fusion(matrices: list[np.ndarray], weights: list[float]) -> np.ndarray:
    fused = np.zeros_like(matrices[0], dtype=np.float64)

    for matrix, weight in zip(matrices, weights, strict=True):
        fused += weight * minmax(matrix)

    return fused


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    candidates = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, candidates], axis=1, kind="stable")

    return candidates[rows, order]
