import numpy as np
import scipy.linalg

from ..metrics.original_fvmd import calculate_activation_statistics, calculate_frechet_distance, to_feats
from . import EVAL_GRID_SHAPE, PAPER_FRAMES

LRTL_RANK = 5


def frame_errors(pred, gt):
    return np.square(pred.astype(np.float64) - gt.astype(np.float64)).mean(axis=(-2, -1))


def sample_counts(num_samples):
    return [k for k in (1, 2, 4, 8, 16, 32, 64) if k < num_samples] + [num_samples]


def mse_summary(errors, mean_errors, frames):
    per_sample = errors[:, frames].mean(axis=1)
    ks = sample_counts(len(per_sample))
    return {
        "mse": float(per_sample[0]),
        "mse_mean": float(per_sample.mean()),
        "best_of_k": {k: float(per_sample[:k].min()) for k in ks},
        "mse_of_mean": {k: float(mean_errors[k][frames].mean()) for k in ks},
    }


PAPER_SLICE = slice(0, PAPER_FRAMES)
FUTURE_SLICE = slice(1, None)


def visible_squared_distance(pred, gt, visibility):
    vis = visibility.astype(np.float64).copy()
    vis[0] = 1.0
    sq = np.square(pred.astype(np.float64) - gt.astype(np.float64)).sum(axis=-1)
    return ((sq * vis).sum(axis=1) / vis.sum(axis=0)).mean(axis=1)


def low_rank_residual(tracks, rank=LRTL_RANK):
    matrix = tracks.astype(np.float64).reshape(*tracks.shape[:-2], -1)
    singular = np.linalg.svd(matrix, compute_uv=False)
    return np.sqrt(np.square(singular[..., rank:]).sum(axis=-1))


def fvmd_features(tracks, grid_shape=EVAL_GRID_SHAPE, cell_size=5, cube_frames=4):
    b, t, n, c = tracks.shape
    grid = np.asarray(tracks, dtype=np.float32).reshape(b, t, *grid_shape, c)
    return to_feats(grid, cell_size=cell_size, cube_frames=cube_frames).astype(np.float32)


def frechet_distance(generated, reference, eps=1e-5):
    x1 = np.asarray(generated, dtype=np.float64)
    x2 = np.asarray(reference, dtype=np.float64)
    d = x1.shape[1]
    if x1.shape[0] + x2.shape[0] - 2 >= d:
        m1, s1 = calculate_activation_statistics(x1)
        m2, s2 = calculate_activation_statistics(x2)
        return float(calculate_frechet_distance(m1, s1, m2, s2, eps=eps))
    m1, m2 = x1.mean(axis=0), x2.mean(axis=0)
    c1 = (x1 - m1) / np.sqrt(x1.shape[0] - 1)
    c2 = (x2 - m2) / np.sqrt(x2.shape[0] - 1)
    stacked = np.concatenate([c1, c2])
    gram = stacked @ stacked.T
    values, vectors = np.linalg.eigh(gram)
    keep = values > values.max() * 1e-12
    basis = (stacked.T @ vectors[:, keep]) / np.sqrt(values[keep])
    p1, p2 = c1 @ basis, c2 @ basis
    a = p1.T @ p1 + eps * np.eye(basis.shape[1])
    b = p2.T @ p2 + eps * np.eye(basis.shape[1])
    chol = np.linalg.cholesky(a)
    eigenvalues = scipy.linalg.eigvalsh(chol.T @ b @ chol)
    trace_sqrt = np.sqrt(np.clip(eigenvalues, 0, None)).sum() + (d - basis.shape[1]) * eps
    diff = m1 - m2
    return float(diff @ diff + np.square(c1).sum() + np.square(c2).sum() - 2 * trace_sqrt)
