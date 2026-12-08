"""External and internal clustering metrics with correct Hungarian ACC."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (normalized_mutual_info_score, adjusted_rand_score,
                             silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """One-to-one clustering ACC using Hungarian assignment; unequal k allowed.

    Args: Label vectors of equal length; arbitrary integer/string labels.
    Returns: Accuracy [0,1], without assuming label integer identities match.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError('Invalid label array lengths')
    classes, yi = np.unique(y_true, return_inverse=True)
    clusters, pi = np.unique(y_pred, return_inverse=True)
    confusion = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    np.add.at(confusion, (yi, pi), 1)
    rows, cols = linear_sum_assignment(confusion.max() - confusion)
    return float(confusion[rows, cols].sum() / len(yi))


def evaluate(x: np.ndarray, y_true: np.ndarray, labels: np.ndarray,
             seed: int = 42, silhouette_sample: int = 900) -> dict[str, float]:
    """Return five (ACC, NMI, ARI, silhouette, DBI, CH) metrics; NaN if not defined."""
    labels = np.asarray(labels)
    scores = {'ACC': clustering_accuracy(y_true, labels),
              'NMI': float(normalized_mutual_info_score(y_true, labels)),
              'ARI': float(adjusted_rand_score(y_true, labels))}
    ncl = len(np.unique(labels))
    if 2 <= ncl < len(labels):
        if len(x) > silhouette_sample:
            rng = np.random.default_rng(seed)
            selected = np.sort(rng.choice(len(x), silhouette_sample, replace=False))
        else:
            selected = np.arange(len(x))
        short = labels[selected]
        if 2 <= len(np.unique(short)) < len(short):
            scores['Silhouette'] = float(silhouette_score(x[selected], short))
        else:
            scores['Silhouette'] = np.nan
        scores['DBI'] = float(davies_bouldin_score(x, labels))
        scores['CH'] = float(calinski_harabasz_score(x, labels))
    else:
        scores.update(Silhouette=np.nan, DBI=np.nan, CH=np.nan)
    return scores


def relative_error(reproduced: float, reported: float) -> float:
    """Relative discrepancy in percent (NaN when reported value = 0)."""
    return abs(reproduced - reported)/abs(reported)*100 if reported else float('nan')
