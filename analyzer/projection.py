import numpy as np


def rbf(x: np.ndarray, anchors: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Map a feature vector to anchor similarities via Gaussian RBF.

    Args:
        x:       (n_features,)
        anchors: (n_anchors, n_features)
        sigmas:  (n_anchors,)  per-anchor bandwidth

    Returns:
        (n_anchors,) similarity vector in [0, 1]
    """
    sq_dist = np.sum((anchors - x) ** 2, axis=1)
    return np.exp(-sq_dist / (2 * sigmas ** 2))


def fit_anchors(X: np.ndarray, n_anchors: int, k_nn: int = 10, random_state: int = 0):
    """Select anchors via k-means and estimate per-anchor sigma.

    Args:
        X:          (n_samples, n_features)
        n_anchors:  number of anchors (= output dimensionality)
        k_nn:       neighbours used for sigma estimation
        random_state: for reproducibility

    Returns:
        anchors: (n_anchors, n_features)
        sigmas:  (n_anchors,)
    """
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors

    km = KMeans(n_clusters=n_anchors, random_state=random_state, n_init="auto")
    km.fit(X)
    anchors = km.cluster_centers_

    nbrs = NearestNeighbors(n_neighbors=k_nn + 1).fit(X)
    sigmas = []
    for anchor in anchors:
        dists, _ = nbrs.kneighbors([anchor])
        sigmas.append(float(np.median(dists[0][1:])))
    sigmas = np.array(sigmas)

    return anchors, sigmas


def project(X: np.ndarray, anchors: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Project a batch of feature vectors through the anchor RBF.

    Args:
        X:       (n_samples, n_features)
        anchors: (n_anchors, n_features)
        sigmas:  (n_anchors,)

    Returns:
        (n_samples, n_anchors)
    """
    return np.stack([rbf(x, anchors, sigmas) for x in X])
