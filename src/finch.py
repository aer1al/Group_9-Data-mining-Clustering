"""Independent educational reimplementation of FINCH (Sarfraz et al., CVPR 2019).

Reconstructed from the PAPER (Equation 1, Algorithms 1 and 2), NOT copied from
any authors' repository. Scikit-learn is only used for nearest-neighbor search.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.neighbors import NearestNeighbors


class _DSU:
    """Disjoint-set union with path compression and union by size."""
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)
        self.sizes = np.ones(n, dtype=np.int64)

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = int(self.parent[a])
        return a

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.sizes[a] < self.sizes[b]:
            a, b = b, a
        self.parent[b] = a
        self.sizes[a] += self.sizes[b]


def _as_matrix(data: np.ndarray) -> np.ndarray:
    """Validate (n_samples, n_features) finite numeric input and return float64."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] == 0:
        raise ValueError('X must be a 2D array with >= 2 rows and >= 1 columns')
    if not np.isfinite(x).all():
        raise ValueError('X contains NaN/inf; impute before calling FINCH')
    return x


def first_neighbor_indices(x: np.ndarray, metric: str = 'euclidean') -> np.ndarray:
    """Find first nearest OTHER point for each row; supports euclidean/cosine.

    Args:
        x: Finite feature matrix (n, d).
        metric: Scikit-learn neighbor metric ('euclidean' or 'cosine').
    Returns:
        1D integer indices, never equal to their own row index.
    """
    x = _as_matrix(x)
    if metric not in ('euclidean', 'cosine'):
        raise ValueError('Supported metrics: euclidean, cosine')
    if metric == 'cosine' and np.any(np.linalg.norm(x, axis=1) < 1e-15):
        raise ValueError('Cosine cannot be evaluated with all-zero rows')
    n = len(x)
    # 3 rather than 2 handles identical vectors where a self hit may tie.
    neighbors = NearestNeighbors(n_neighbors=min(3, n), algorithm='brute', metric=metric)
    neighbors.fit(x)
    distances, inds = neighbors.kneighbors(x)
    result = np.empty(n, dtype=np.int64)
    for i in range(n):
        valid = inds[i] != i
        # For duplicate rows sklearn may not return the self index among 3 hits;
        # in either case choose the best other index without assuming self is rank 0.
        good = inds[i, valid]
        dd = distances[i, valid]
        result[i] = int(good[np.argmin(dd)])
    return result


def links_to_labels(nn: np.ndarray, *, reciprocal_only: bool = False) -> np.ndarray:
    """Recover connected components of paper's Equation 1 using union-find.

    The paper specifies (i->nn[i]), reverse edges, and shared-neighbor links.
    All shared-neighbor links are already connected through their common neighbor,
    so unioning (i, nn[i]) is EXACTLY equivalent for connected components.
    The reciprocal-only flag intentionally removes non-mutual edges for ablation.
    """
    nn = np.asarray(nn, dtype=np.int64)
    n = len(nn)
    if n == 0 or np.any((nn < 0) | (nn >= n)):
        raise ValueError('Invalid nearest-neighbor indices')
    dsu = _DSU(n)
    for i, j in enumerate(nn):
        if i == j:
            raise ValueError('First neighbor cannot be self')
        if not reciprocal_only or nn[j] == i:
            dsu.union(i, int(j))
    roots = np.fromiter((dsu.find(i) for i in range(n)), dtype=np.int64)
    # Consecutive cluster labels are deterministic by order of first appearance.
    _, inverse = np.unique(roots, return_inverse=True)
    return inverse.astype(np.int64)


def representative_points(x: np.ndarray, labels: np.ndarray,
                          method: str = 'mean') -> np.ndarray:
    """Compute cluster centroids (paper) or within-cluster medoids (ablation).

    Args:
        x: Input feature matrix.
        labels: Nonnegative cluster labels, one per row.
        method: 'mean' for FINCH, 'medoid' for the designed ablation.
    Returns:
        (k,d) representative matrix.
    """
    if method not in ('mean', 'medoid'):
        raise ValueError('method must be mean or medoid')
    unique = np.unique(labels)
    representatives = []
    for k in unique:
        subset = x[labels == k]
        if method == 'mean' or len(subset) <= 2:
            representatives.append(np.mean(subset, axis=0))
        else:
            # Only for modest clusters during ablation; memory O(cluster_size^2).
            sq = np.sum(subset * subset, axis=1)
            distances = np.maximum(sq[:, None] + sq[None, :] - 2*subset@subset.T, 0)
            representatives.append(subset[np.argmin(distances.sum(axis=1))])
    return np.asarray(representatives)


@dataclass
class FINCHResult:
    """All fine-to-coarse partitions, labels have length n_samples."""
    partitions: list[np.ndarray]
    cluster_counts: list[int]


def finch(x: np.ndarray, metric: str = 'euclidean',
          representative: str = 'mean', reciprocal_only: bool = False) -> FINCHResult:
    """Run FINCH Algorithm 1 from paper, excluding final single-cluster merge.

    Args:
        x: (n_samples, n_features) numeric data, already preprocessed.
        metric: Euclidean (paper) or cosine (experimental variant).
        representative: 'mean' (paper) or 'medoid' (ablation).
        reciprocal_only: False (paper) or True (ablation).
    Returns:
        FINCHResult containing consecutive nested partitions and cluster counts.
    """
    x = _as_matrix(x)
    current = links_to_labels(first_neighbor_indices(x, metric),
                              reciprocal_only=reciprocal_only)
    partitions = [current.copy()]
    counts = [len(np.unique(current))]
    # The authors stop before the final trivial all-in-one merge if it occurs
    # during recursive coarse merging; first partition may itself be one cluster.
    while counts[-1] > 1:
        reps = representative_points(x, current, method=representative)
        if len(reps) <= 2:
            break
        coarsened = links_to_labels(first_neighbor_indices(reps, metric),
                                    reciprocal_only=reciprocal_only)
        merged = coarsened[current]
        _, merged = np.unique(merged, return_inverse=True)
        count = int(np.unique(merged).size)
        if count <= 1 or count >= counts[-1]:
            break
        current = merged
        partitions.append(current.copy())
        counts.append(count)
    return FINCHResult(partitions, counts)


def refine_to_k(x: np.ndarray, partition: np.ndarray, k: int,
                metric: str = 'euclidean') -> np.ndarray:
    """Paper Algorithm 2: merge one connected FINCH pair at a time to target k.

    Recomputes first-neighbor adjacency on cluster means after each merge;
    considers directed first-neighbor edges and all pairs sharing a first
    neighbor, then merges the edge with minimum representative distance.
    This k-aware optional mode is NOT parameter-free FINCH.
    """
    x = _as_matrix(x)
    labels = np.asarray(partition, dtype=np.int64).copy()
    if len(labels) != len(x):
        raise ValueError('Labels and X must have the same number of rows')
    if not 1 <= k <= len(np.unique(labels)):
        raise ValueError('k must be in [1, number of clusters in partition]')
    while len(np.unique(labels)) > k:
        unique, labels = np.unique(labels, return_inverse=True)
        reps = representative_points(x, labels)
        nn = first_neighbor_indices(reps, metric)
        candidates: set[tuple[int, int]] = set()
        for i, j in enumerate(nn):
            candidates.add(tuple(sorted((i, int(j)))))
        grouped: dict[int, list[int]] = {}
        for i, j in enumerate(nn):
            grouped.setdefault(int(j), []).append(i)
        for group in grouped.values():
            for ai in range(len(group)):
                for bi in range(ai+1, len(group)):
                    candidates.add(tuple(sorted((group[ai], group[bi]))))
        if not candidates:
            raise RuntimeError('No candidate edges to merge')
        if metric == 'cosine':
            norm = np.linalg.norm(reps, axis=1)
            def distance(pair):
                a, b = pair
                return 1 - np.dot(reps[a], reps[b]) / (norm[a]*norm[b])
        else:
            def distance(pair):
                a, b = pair
                return float(np.sum((reps[a]-reps[b])**2))
        a, b = min(sorted(candidates), key=distance)
        labels[labels == b] = a
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def choose_partition_unsupervised(result: FINCHResult, x: np.ndarray,
                                  max_samples: int = 1000, seed: int = 42) -> tuple[np.ndarray, int]:
    """Choose a nontrivial hierarchy level via silhouette without ground truth.

    Silhouette is evaluated on a deterministic subset for large datasets.
    Fallback returns the first partition if all candidates are invalid.
    """
    from sklearn.metrics import silhouette_score
    n = len(x)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(n, min(max_samples, n), replace=False))
    valid = []
    for idx, labels in enumerate(result.partitions):
        short = labels[sample]
        c = len(np.unique(short))
        if 2 <= c < len(sample):
            valid.append((float(silhouette_score(x[sample], short)), idx))
    best = max(valid, default=(0.0, 0))[1]
    return result.partitions[best].copy(), best


# Historical MATLAB distance guard, independently implemented for replication.
# Source: https://github.com/QinghaiZheng1992/FINCH-Clustering-OLD/tree/master/matlab
# The full Equation 1 graph is necessary: shared-neighbor edges cannot be
# discarded before distance pruning, unlike unpruned connected components.
def _guarded_edges(x: np.ndarray, metric: str):
    from scipy.spatial.distance import cdist
    distances = cdist(x, x, metric=metric)
    if not np.isfinite(distances).all():
        raise ValueError('Non-finite pairwise distances')
    np.fill_diagonal(distances, np.inf)
    nn = np.argmin(distances, axis=1)
    direct = np.zeros(distances.shape, dtype=bool)
    direct[np.arange(len(x)), nn] = True
    edges = direct | direct.T | (nn[:, None] == nn[None, :])
    np.fill_diagonal(edges, False)
    return distances, edges


def finch_distance_guard(x: np.ndarray, metric: str = 'cosine') -> FINCHResult:
    """Historical FINCH variant: cap later merges by the maximum first-level
    Equation 1 edge distance. No labels, requested k or score enter the rule.
    Exact dense distances, intended for small benchmark datasets.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    x = _as_matrix(x)
    d, edges = _guarded_edges(x, metric)
    limit = float(d[edges].max())
    count, current = connected_components(csr_matrix(edges), directed=False)
    partitions = [current.copy()]
    counts = [int(count)]
    while count > 1:
        reps = representative_points(x, current)
        d, edges = _guarded_edges(reps, metric)
        n_next, coarse = connected_components(csr_matrix(edges & (d <= limit)), directed=False)
        if n_next <= 1 or n_next >= count:
            break
        current = coarse[current]
        partitions.append(current.copy())
        counts.append(int(n_next))
        if count - n_next <= 1:
            break
        count = n_next
    return FINCHResult(partitions, counts)
