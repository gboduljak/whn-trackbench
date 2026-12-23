import numpy as np

K_NEAREST = 3


def pairwise_distances(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return np.stack([((b - x) ** 2).sum(axis=1) for x in a]) / (a.shape[1] / 2)


def coverage_from_distances(d_gg, d_rr, d_gr, k=K_NEAREST):
    n, m = d_gr.shape
    radius_g = np.sort(d_gg, axis=1)[:, k]
    radius_r = np.sort(d_rr, axis=1)[:, k]
    in_reference_ball = d_gr <= radius_r[None, :]
    in_generated_ball = d_gr <= radius_g[:, None]
    both = np.block([[d_gg, d_gr], [d_gr.T, d_rr]])
    np.fill_diagonal(both, np.inf)
    is_reference = np.arange(n + m) >= n
    between_generated, between_reference = d_gg[np.triu_indices(n, 1)], d_rr[np.triu_indices(m, 1)]
    return {
        "diversity": between_generated.mean(),
        "diversity_reference": between_reference.mean(),
        "distance": d_gr.mean(),
        "nearest_generated": d_gr.min(axis=0).mean(),
        "nearest_reference": d_gr.min(axis=1).mean(),
        "precision": in_reference_ball.any(axis=1).mean(),
        "recall": in_generated_ball.any(axis=0).mean(),
        "density": in_reference_ball.sum(axis=1).mean() / k,
        "coverage": in_reference_ball.any(axis=0).mean(),
        "one_nn_accuracy": (is_reference[both.argmin(axis=1)] == is_reference).mean(),
        "energy_distance": 2 * np.sqrt(d_gr).mean() - np.sqrt(between_generated).mean() - np.sqrt(between_reference).mean(),
    }


def coverage(generated, reference, k=K_NEAREST):
    return coverage_from_distances(pairwise_distances(generated, generated), pairwise_distances(reference, reference),
                                   pairwise_distances(generated, reference), k=k)

