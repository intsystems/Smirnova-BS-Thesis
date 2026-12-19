import numpy as np

def smap(x, y, library, queries, theta, selected=None):
    """
    x - video features: raw (N, m), latent (N, k), or empty (N, 0) for sensor_smap
    y - all current sensor channels (N, 6) or all latent coordinates (N, k)
    Each state concatenates the selected video features and the entire current y.
    library - indices of library transitions
    queries - indices for predictions
    theta - localization parameter for distances between states
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    library, queries = np.asarray(library, int), np.asarray(queries, int)

    if theta < 0 or not len(library) or not len(queries):
        raise ValueError("Nonnegative theta and nonempty library/queries required")
    if library.min() < 0 or library.max() + 1 >= len(y) or queries.min() < 0 or queries.max() >= len(y):
        raise ValueError("Invalid transition or query indices")
    if library.max() + 1 > queries.min():
        raise ValueError("Library contains a transition not yet observed at query time")
    
    result = np.empty((len(queries), y.shape[1]))
    ranks = []
    for j in range(y.shape[1]):
        features = x if selected is None else x[:, selected[j]]
        states = np.column_stack([features, y])
        design = np.column_stack([np.ones(len(library)), states[library]])
        target = y[library + 1, j]

        if not np.isfinite(design).all() or not np.isfinite(target).all():
            raise ValueError("Non-finite library states")
        
        for q, t in enumerate(queries):
            distances = np.linalg.norm(states[library] - states[t], axis=1)
            if not np.isfinite(distances).all():
                raise ValueError("Non-finite query state")
            mean = distances.mean()
            weights = np.ones(len(library)) if mean == 0 else np.exp(-theta * distances / mean)
            beta, _, rank, _ = np.linalg.lstsq(design * weights[:, None], target * weights, rcond=None)
            result[q, j] = np.r_[1.0, states[t]] @ beta
            ranks.append(int(rank < design.shape[1]))
    return result, {"rank_deficient_fits": sum(ranks), "total_fits": len(ranks)}


def ccm_selection(x, y, train_end, valid, k, embedding=3, delay=1):
    """X -> Y reconstruction on training data only, E+1 neighbours, self excluded.

    Rank by time correlation at the full available training library. This is a
    feature selector, not a claim that convergence or causality was established.
    """
    if embedding < 1 or delay < 1 or not 1 <= k <= x.shape[1]:
        raise ValueError("Invalid CCM selection parameters")
    times = np.arange((embedding - 1) * delay, train_end)
    keep = np.ones(len(times), dtype=bool)
    for lag in range(embedding):
        keep &= valid[times - lag * delay]
    times = times[keep]
    if len(times) < embedding + 3:
        raise ValueError("Too few valid delay vectors for CCM selection")
    scores = np.zeros((y.shape[1], x.shape[1]))
    for col in range(x.shape[1]):
        states = np.column_stack([x[times - lag * delay, col] for lag in range(embedding)])
        distances = np.linalg.norm(states[:, None] - states[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        neighbours = np.argsort(distances, axis=1, kind="stable")[:, :embedding + 1]
        d = np.take_along_axis(distances, neighbours, axis=1)
        weights = np.empty_like(d)
        ordinary = d[:, 0] > 0
        weights[ordinary] = np.exp(-d[ordinary] / d[ordinary, :1])
        # Exact matches share all the weight when the nearest distance is zero.
        weights[~ordinary] = (d[~ordinary] == 0).astype(float)
        weights /= weights.sum(axis=1, keepdims=True)
        reconstructed = (y[times[neighbours]] * weights[:, :, None]).sum(axis=1)
        truth = y[times]
        rc, tc = reconstructed - reconstructed.mean(axis=0), truth - truth.mean(axis=0)
        denominator = np.linalg.norm(rc, axis=0) * np.linalg.norm(tc, axis=0)
        scores[:, col] = np.divide((rc * tc).sum(axis=0), denominator,
                                    out=np.zeros(y.shape[1]), where=denominator > 0)
    selected = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return selected, scores
