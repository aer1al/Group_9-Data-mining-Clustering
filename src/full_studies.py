"""Independently designed *analogue* experiments for FINCH CVPR 2019 Tables 2--6.

IMPORTANT: these experiments cover the *questions* asked in the paper, not its
original data, hardware, feature extractors, or numerical results. No accuracy
or run-time here is presented as a verified reproduction of the paper.
FINCH core is independently implemented in src/finch.py (no authors' code).
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .data import ROOT, built_in
from .finch import finch, refine_to_k, choose_partition_unsupervised
from .metrics import evaluate
from .tracking import log_results

SAVE = ROOT / 'results' / 'full_scope'
PAPER_NMI = {
    'Mice Protein': (51.64, 1077, 'Table 2, FINCH estimated k=8'),
    'REUTERS 10k': (44.88, 10000, 'Table 2, FINCH estimated k=4'),
    'STL-10': (85.05, 13000, 'Table 2, FINCH estimated k=10'),
    'MNIST 10k CNN': (97.55, 10000, 'Table 2, FINCH estimated k=10'),
    'MNIST 70k CNN': (98.84, 70000, 'Table 2, FINCH estimated k=10'),
    'BBTs01': (89.79, 199346, 'Table 3, FINCH estimated k=6'),
    'BFs05': (82.46, 206254, 'Table 3, FINCH estimated k=7'),
    'MNIST 8M CNN estimated': (96.55, 8100000, 'Table 4, estimated k=13'),
    'MNIST 8M CNN true': (99.54, 8100000, 'Table 4, oracle k=10'),
    'MNIST 8M PIXELS estimated': (46.49, 8100000, 'Table 4, estimated k=11'),
    'MNIST 8M PIXELS true': (63.84, 8100000, 'Table 4, oracle k=10'),
}
PAPER_ACC_DEEP = {
    'MNIST 70k PIXELS': (74.00, 91.89),
    'REUTERS-10K': (66.14, 81.46),
    'STL-10': (85.28, 95.24),
}


def _save(frame: pd.DataFrame, filename: str, experiment: str) -> pd.DataFrame:
    """Write deterministic CSV and optionally emit records to online W&B."""
    SAVE.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SAVE / filename, index=False, float_format='%.8f')
    log_results(frame.to_dict('records'), experiment)
    return frame


def paper_reference_tables() -> pd.DataFrame:
    """Store true *reported* paper numbers without mislabeling them as our runs."""
    rows = [dict(dataset=name, paper_NMI_percent=pct, paper_n=n, source=note,
                 own_NMI_percent=np.nan, relative_difference_percent=np.nan,
                 comparison_status='NOT COMPARABLE: feature/data not identical')
            for name, (pct, n, note) in PAPER_NMI.items()]
    return _save(pd.DataFrame(rows), '00_paper_reference_NMI.csv', 'paper_reference')


def _one_row(x: np.ndarray, y: np.ndarray, labels: np.ndarray,
             dataset: str, method: str, elapsed: float, category: str) -> dict:
    """Summarize clustering output using six metrics; labels are evaluation-only."""
    return dict(study=category, dataset=dataset, n=len(x), d=x.shape[1], method=method,
                true_k=len(np.unique(y)), pred_k=len(np.unique(labels)),
                runtime_seconds=round(elapsed, 5), **evaluate(x, y, labels))


def _comparison(x: np.ndarray, y: np.ndarray, name: str, category: str) -> list[dict]:
    """FINCH auto, FINCH oracle-k, KMeans k and Ward k on identical features.

    Labels y are ONLY used for metrics, except the explicitly named oracle-k
    configurations that choose k from the true number of classes.
    """
    rows = []
    start = perf_counter()
    hierarchy = finch(x)
    auto, _ = choose_partition_unsupervised(hierarchy, x, max_samples=500)
    elapsed = perf_counter() - start
    rows.append(_one_row(x, y, auto, name, 'FINCH_silhouette_auto', elapsed, category))
    k = len(np.unique(y))
    eligible = [p for p, c in zip(hierarchy.partitions, hierarchy.cluster_counts) if c >= k]
    start = perf_counter()
    oracle = refine_to_k(x, eligible[-1], k) if eligible else hierarchy.partitions[0]
    rows.append(_one_row(x, y, oracle, name, 'FINCH_oracle_true_k', elapsed + perf_counter()-start, category))
    start = perf_counter()
    km = KMeans(n_clusters=k, n_init=10, random_state=2026).fit_predict(x)
    rows.append(_one_row(x, y, km, name, 'KMeans_oracle_true_k', perf_counter()-start, category))
    start = perf_counter()
    wd = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(x)
    rows.append(_one_row(x, y, wd, name, 'Ward_oracle_true_k', perf_counter()-start, category))
    return rows


def study_table2_offline() -> pd.DataFrame:
    """Table 2-style small-data comparison on public scikit-learn proxy datasets."""
    paper_reference_tables()
    rows = []
    for name in ('wine', 'digits'):
        x, y = built_in(name)
        rows.extend(_comparison(x, y, f'{name}_OFFLINE_PROXY', 'table2_analogue'))
    return _save(pd.DataFrame(rows), '01_table2_small_comparison.csv', 'table2_offline')


def _synthetic_faces(seed: int, n: int, classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct explicitly SYNTHETIC high-dimensional/unequal-size face proxy.

    NOT real face features. Used to test scaling and class imbalance only.
    """
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.full(classes, 1.7))
    counts = rng.multinomial(n-classes, weights) + 1
    centers = rng.normal(0, 3.0, size=(classes, 48))
    pieces, lab = [], []
    for j, count in enumerate(counts):
        pieces.append(centers[j] + rng.normal(0, 1.0, size=(count, 48)))
        lab.extend([j] * count)
    x = np.vstack(pieces)
    y = np.asarray(lab)
    order = rng.permutation(n)
    return StandardScaler().fit_transform(x[order]), y[order]


def study_table3_faces_proxy() -> pd.DataFrame:
    """Table 3-style two independent *synthetic*, imbalanced high-dimensional datasets."""
    rows = []
    for name, n, cls, seed in [('face_proxy_A', 1200, 5, 15), ('face_proxy_B', 1600, 6, 25)]:
        x, y = _synthetic_faces(seed, n, cls)
        rows.extend(_comparison(x, y, name+'_SYNTHETIC', 'table3_analogue'))
    return _save(pd.DataFrame(rows), '02_table3_face_proxy.csv', 'table3_face_proxy')


def _digit_proxy(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample DIGITS observations with replacement + independent noise.

    This approximates high-volume handwritten digit observations, but is NOT
    8.1 million MNIST samples, and duplicated source digits are not independent.
    """
    x0, y0 = built_in('digits')
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(x0), n)
    return (x0[picks] + rng.normal(0, .32, size=(n, x0.shape[1]))).astype(np.float32), y0[picks]


def study_table4_large_proxy(n_values: tuple[int, ...] = (1200, 2400)) -> pd.DataFrame:
    """Table 4-style sample-size stress test; NEVER claim an 8M reproduction."""
    rows = []
    for n in n_values:
        x, y = _digit_proxy(n, seed=2026+n)
        rows.extend(_comparison(x, y, f'digits_resampled_n{n}_PROXY', 'table4_analogue'))
    return _save(pd.DataFrame(rows), '03_table4_large_proxy.csv', 'table4_large_proxy')


def study_table5_runtime(n_values: tuple[int,...] = (150, 300, 600, 1200), repeats: int = 3) -> pd.DataFrame:
    """Timing FINCH/KMeans/Ward on the same hardware and n; not paper timing."""
    x0, y0 = built_in('digits')
    records = []
    for n in n_values:
        for rep in range(repeats):
            rng = np.random.default_rng(10000+rep)
            take = rng.choice(len(x0), n, replace=False)
            x, y = x0[take], y0[take]
            k = len(np.unique(y))
            for method in ('FINCH','KMeans','Ward'):
                st = perf_counter()
                if method == 'FINCH':
                    h = finch(x)
                    labels = choose_partition_unsupervised(h, x, max_samples=300)[0]
                elif method == 'KMeans':
                    labels = KMeans(n_clusters=k, random_state=2026, n_init=5).fit_predict(x)
                else:
                    labels = AgglomerativeClustering(n_clusters=k).fit_predict(x)
                records.append(dict(dataset='digits_subset_OFFLINE_PROXY', method=method,
                    n=n, d=x.shape[1], repeat=rep, runtime_seconds=round(perf_counter()-st, 6),
                    NMI=evaluate(x,y,labels)['NMI']))
    df = _save(pd.DataFrame(records), '04_table5_runtime_raw.csv', 'table5_runtime')
    stats = df.groupby(['method','n'],as_index=False).agg(
        mean_runtime_seconds=('runtime_seconds','mean'),std_runtime_seconds=('runtime_seconds','std'),
        mean_NMI=('NMI','mean'), runs=('repeat','count'))
    _save(stats,'04_table5_runtime_summary.csv','table5_runtime_summary')
    return stats


def _latent_features(net: MLPClassifier, x: np.ndarray) -> np.ndarray:
    """Extract last hidden layer of a fitted scikit-learn neural network."""
    z = np.asarray(x, dtype=np.float64)
    for w, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
        z = np.maximum(z @ w + b, 0.0)
    return StandardScaler().fit_transform(z)


def study_table6_deep_proxy() -> pd.DataFrame:
    """FINCH pseudo-label training of a two-hidden-layer neural network.

    Comparison motivated by paper Table 6, but the model and Digits dataset
    differ from the paper's MNIST70k/REUTERS/STL-10 configuration.
    True labels never enter fitting: only generated FINCH cluster labels do.
    """
    x, y = built_in('digits')
    rows = []
    st = perf_counter()
    base = finch(x)
    pseudo, _ = choose_partition_unsupervised(base, x, max_samples=500)
    rows.append(_one_row(x,y,pseudo,'digits_OFFLINE_PROXY','FINCH_before_self_training',
                        perf_counter()-st,'table6_analogue'))
    if len(np.unique(pseudo)) < 2:
        raise RuntimeError('Need at least 2 pseudo-label classes for self training')
    st = perf_counter()
    net = MLPClassifier(hidden_layer_sizes=(64,32), activation='relu',
                        random_state=2026, max_iter=300, batch_size=128, early_stopping=False,
                        learning_rate_init=.002)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        net.fit(x,pseudo)
    learned = _latent_features(net,x)
    refined = finch(learned)
    trained, _ = choose_partition_unsupervised(refined,learned,max_samples=500)
    rows.append(_one_row(learned,y,trained,'digits_OFFLINE_PROXY',
            'FINCH_after_pseudolabel_MLP',perf_counter()-st,'table6_analogue'))
    return _save(pd.DataFrame(rows),'05_table6_deep_proxy.csv','table6_pseudo_label')


def study_robust_ablation(repeats: int = 8) -> pd.DataFrame:
    """Designed ablation: seed variability under additive Gaussian noise.

    New random noise each seed; report distribution, not one lucky seed.
    """
    x,y=built_in('wine')
    records=[]
    for sigma in (0.0,0.15,0.3,0.6):
        for seed in range(repeats):
            rng=np.random.default_rng(2026+seed)
            xx=x+sigma*rng.normal(size=x.shape)
            h=finch(xx)
            labels,lev=choose_partition_unsupervised(h,xx)
            records.append(dict(sigma=sigma,seed=seed,selected_level=lev+1,
                    pred_k=len(np.unique(labels)),**evaluate(xx,y,labels)))
    df=_save(pd.DataFrame(records),'06_ablation_noise_multi_seed.csv','ablation_multiseed')
    summarised=df.groupby('sigma',as_index=False).agg(mean_NMI=('NMI','mean'),
        sd_NMI=('NMI','std'),mean_ARI=('ARI','mean'),mean_ACC=('ACC','mean'),
        mean_pred_k=('pred_k','mean'),runs=('seed','count'))
    _save(summarised,'06_ablation_noise_summary.csv','ablation_multiseed_summary')
    return summarised


def make_figures() -> None:
    """Draw paper-inspired but original plots exclusively from produced CSV data."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SAVE.mkdir(parents=True,exist_ok=True)
    time_df=pd.read_csv(SAVE/'04_table5_runtime_summary.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    for method,g in time_df.groupby('method'):
        ax.errorbar(g.n,g.mean_runtime_seconds,yerr=g.std_runtime_seconds,
                    marker='o',label=method,capsize=2)
    ax.set(xlabel='Number of samples',ylabel='Wall time (s)',
           title='Table 5 analogue: same hardware, DIGITS subsamples')
    ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(SAVE/'runtime_analogue.png',dpi=170);plt.close(fig)
    a=pd.read_csv(SAVE/'06_ablation_noise_summary.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    ax.errorbar(a.sigma,a.mean_NMI,yerr=a.sd_NMI,marker='o',capsize=3)
    ax.set(xlabel='Gaussian noise sigma',ylabel='NMI (mean +/- sample SD)',
            title='Ablation: Wine, 8 random seeds / noise level')
    ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(SAVE/'multiseed_ablation.png',dpi=170);plt.close(fig)


def run_full_offline(*, deep: bool = True) -> dict[str,pd.DataFrame]:
    """Run all five paper-experiment analogues plus multi-seed ablation.

    Args: deep controls separate neural pseudo-label experiment.
    Returns: dictionary of result tables; also writes all CSV/PNG under results.
    """
    out={
        'table2':study_table2_offline(),
        'table3':study_table3_faces_proxy(),
        'table4':study_table4_large_proxy(),
        'table5':study_table5_runtime(),
        'ablation':study_robust_ablation(),
    }
    if deep:
        out['table6']=study_table6_deep_proxy()
    make_figures()
    return out
