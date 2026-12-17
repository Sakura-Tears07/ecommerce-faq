"""混合排序：两路分数先做列内归一化，再按权重相加。"""

import numpy as np


def minmax_columns(scores: np.ndarray) -> np.ndarray:
    low = scores.min(axis=0)
    high = scores.max(axis=0)
    return (scores - low) / np.clip(high - low, 1e-6, None)


def combine(dense: np.ndarray, sparse: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return sparse
    if alpha >= 1:
        return dense
    return alpha * minmax_columns(dense) + (1.0 - alpha) * minmax_columns(sparse)
