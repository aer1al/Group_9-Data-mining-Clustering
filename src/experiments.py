"""Reproducible comparisons, component ablation, and transfer experiments."""
from __future__ import annotations
import json
from pathlib import Path
from time import perf_counter
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from .finch import finch, choose_partition_unsupervised, refine_to_k
from .data import built_in, original_mice, original_mnist, ROOT
from .metrics import evaluate
from .tracking import log_results

RESULT_DIR = ROOT / 'results'
PAPER_REPORTED_NMI = {'mice': 51.64, 'mnist10k': 97.55}


def run_one(name: str, x: np.ndarray, y: np.ndarray, save_fig: bool = True) -> tuple[pd.DataFrame, list[int]]:
    """Compare own FINCH with library baselines on exactly the same features."""
    k = len(np.unique(y))
    rows = []
    start = perf_counter()
    hierarchy = finch(x)
    total = perf_counter() - start
    labels, index = choose_partition_unsupervised(hierarchy, x)
    options = [('FINCH_auto_silhouette', labels, total),
               ('FINCH_refine_to_true_k_oracle', None, total),
               ('KMeans_true_k', None, 0),
               ('Agglomerative_Ward_true_k', None, 0)]
    for method, labels, runtime in options:
        if labels is None:
            s = perf_counter()
            if method.startswith('FINCH'):
                eligible = [(cnt, partition) for cnt, partition in zip(hierarchy.cluster_counts, hierarchy.partitions) if cnt >= k]
                if eligible:
                    labels = refine_to_k(x, eligible[-1][1], k)
                else:
                    # k cannot be obtained if first FINCH partition already < k.
                    labels = hierarchy.partitions[0]
            elif method == 'KMeans_true_k':
                labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(x)
            else:
                labels = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(x)
            runtime += perf_counter() - s
        metrics = evaluate(x, y, labels)
        rows.append({'dataset': name, 'method': method, 'n': len(y), 'd': x.shape[1],
                     'true_k': k, 'pred_k': len(np.unique(labels)),
                     'runtime_seconds': round(runtime, 4), **metrics})
        if save_fig and method == 'FINCH_auto_silhouette':
            plot_clusters(x, labels, y, name)
    return pd.DataFrame(rows), hierarchy.cluster_counts


def plot_clusters(x: np.ndarray, labels: np.ndarray, truth: np.ndarray, name: str) -> None:
    """Original PCA scatter visualization (not copied from source article)."""
    RESULT_DIR.joinpath('figures').mkdir(parents=True, exist_ok=True)
    xy = PCA(n_components=2, random_state=42).fit_transform(x)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for ax, coloring, title in zip(axes, (truth, labels), ('Ground truth', 'FINCH selected level')):
        ax.scatter(xy[:, 0], xy[:, 1], c=pd.factorize(coloring)[0], cmap='tab20', s=9, alpha=.8)
        ax.set_title(title)
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    fig.suptitle(f'{name}: PCA 2D visualisation (not original paper features)', fontsize=10)
    fig.savefig(RESULT_DIR/'figures'/f'{name}_pca.png', dpi=160)
    plt.close(fig)


def run_main(names: tuple[str, ...] = ('wine', 'digits')) -> pd.DataFrame:
    """Run two reproducible OFFLINE main comparisons using proxy datasets."""
    RESULT_DIR.mkdir(exist_ok=True)
    outputs = []
    hierarchy = {}
    for name in names:
        x, y = built_in(name)
        df, counts = run_one(name, x, y)
        hierarchy[name] = counts
        outputs.append(df)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(RESULT_DIR/'01_main_comparison.csv', index=False)
    (RESULT_DIR/'hierarchy_counts.json').write_text(json.dumps(hierarchy, indent=2))
    log_results(result.to_dict('records'), '01_main_comparison')
    return result


def run_ablation(name: str = 'wine') -> pd.DataFrame:
    """Ablate mean representatives, first-neighbor edges, and cosine metric."""
    x, y = built_in(name)
    records = []
    for label, params in [
        ('FINCH_original', {}),
        ('Ablation_medoid_not_mean', {'representative': 'medoid'}),
        ('Ablation_reciprocal_only', {'reciprocal_only': True}),
        ('Ablation_cosine_distance', {'metric': 'cosine'}),
    ]:
        s = perf_counter()
        result = finch(x, **params)
        labels, idx = choose_partition_unsupervised(result, x)
        records.append({'dataset': name, 'method': label, 'selected_level': idx+1,
                        'hierarchy': str(result.cluster_counts), 'pred_k': len(np.unique(labels)),
                        'runtime_seconds': perf_counter()-s, **evaluate(x, y, labels)})
    df = pd.DataFrame(records)
    RESULT_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULT_DIR/'02_ablation.csv', index=False)
    log_results(records, '02_ablation')
    return df


def run_new() -> pd.DataFrame:
    """Test entirely new Breast Cancer dataset absent from original paper."""
    x, y = built_in('breast_cancer')
    df, counts = run_one('breast_cancer', x, y)
    df.to_csv(RESULT_DIR/'03_new_dataset.csv', index=False)
    log_results(df.to_dict('records'), '03_new_dataset')
    return df


def run_original_paper_dataset(name: str) -> pd.DataFrame:
    """Attempt one genuinely original-dataset experiment, never fake data.

    Paper's CNN representation on MNIST is NOT available; raw pixels are not
    a controlled reproduction. Report numerical deviation only with caveats.
    """
    if name == 'mice':
        x, y = original_mice()
        feature_info = 'UCI median-imputed, standardized (may differ from authors)'
    elif name == 'mnist10k':
        x, y = original_mnist()
        feature_info = 'raw pixels; not comparable directly with authors CNN features'
    else:
        raise ValueError('name must be mice or mnist10k')
    df, counts = run_one(name, x, y)
    df['paper_FINCH_NMI_percent'] = PAPER_REPORTED_NMI[name]
    # Same raw dataset is not enough: preprocessing, representations and
    # partition-selection rule must also match.  Leave numerical error blank.
    df['verified_relative_error_percent'] = np.nan
    df['same_paper_protocol_verified'] = False
    df['feature_caveat'] = feature_info
    df.to_csv(RESULT_DIR/f'04_original_{name}.csv', index=False)
    log_results(df.to_dict('records'), f'04_original_{name}')
    return df
