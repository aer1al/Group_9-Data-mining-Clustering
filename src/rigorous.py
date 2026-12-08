"""Extra experiments designed to test whether FINCH conclusions are robust.

These are independent, reproducible OFFLINE studies on Wine, Digits and a
labelled synthetic mixture, not replacements for the authors' original data.
No original FINCH implementation is imported or reused.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

from .data import ROOT, built_in
from .finch import finch, first_neighbor_indices, choose_partition_unsupervised
from .full_studies import _latent_features
from .metrics import evaluate
from .tracking import log_results

OUT = ROOT / 'results' / 'rigorous'


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Write a deterministic CSV with all observed rows for auditing."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT/name, index=False, float_format='%.8f')
    log_results(df.to_dict('records'), name.removesuffix('.csv'))
    return df


def _finch_auto(x: np.ndarray) -> tuple[np.ndarray, int, list[int]]:
    """Return unsupervised selected partition, level index and all counts."""
    result=finch(x)
    labels, level=choose_partition_unsupervised(result,x,max_samples=500,seed=42)
    return labels, int(level), result.cluster_counts


def noise_neighbor_mechanism(seeds: int = 20) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Measure the chain: added noise -> changed first neighbors -> cluster NMI.

    The same fixed RNG noise realization is reused across sigma within a seed;
    across different seeds independent realizations are generated. This avoids
    confusing a lucky draw with a robust conclusion. KMeans knows true k and
    is explicitly an oracle-k diagnostic, not an equal-information baseline.
    """
    x, y = built_in('wine')
    ref_nn = first_neighbor_indices(x)
    ref_labels, _, _ = _finch_auto(x)
    rows=[]
    for seed in range(seeds):
        z=np.random.default_rng(100_000+seed).normal(size=x.shape)
        for sigma in (0.0,0.15,0.3,0.6,1.0):
            noisy=x+sigma*z
            neighbors=first_neighbor_indices(noisy)
            labels, level, counts=_finch_auto(noisy)
            scores=evaluate(noisy,y,labels)
            km=KMeans(n_clusters=len(np.unique(y)),n_init=5,random_state=seed).fit_predict(noisy)
            rows.append(dict(seed=seed,sigma=sigma,
                  nn_change_fraction=float((neighbors!=ref_nn).mean()),
                  hierarchy_ARI_from_clean=float(adjusted_rand_score(ref_labels,labels)),
                  selected_level=level+1,levels=len(counts),pred_k=len(np.unique(labels)),
                  FINCH_NMI=scores['NMI'],FINCH_ARI=scores['ARI'],FINCH_ACC=scores['ACC'],
                  KMeans_oracle_NMI=evaluate(noisy,y,km)['NMI']))
    raw=_save(pd.DataFrame(rows),'01_neighbor_noise_raw.csv')
    summary=raw.groupby('sigma',as_index=False).agg(
        FINCH_NMI_mean=('FINCH_NMI','mean'),FINCH_NMI_sd=('FINCH_NMI','std'),
        KMeans_oracle_NMI_mean=('KMeans_oracle_NMI','mean'),
        nn_change_mean=('nn_change_fraction','mean'),
        partition_ARI_mean=('hierarchy_ARI_from_clean','mean'),
        pred_k_mean=('pred_k','mean'),pred_k_sd=('pred_k','std'),
        trials=('seed','count'))
    return raw,_save(summary,'01_neighbor_noise_summary.csv')


def overlap_imbalance_study() -> tuple[pd.DataFrame,pd.DataFrame]:
    """Stress first-neighbor linkage with separated vs overlapping, skewed groups.

    Classes are deliberately unbalanced and centers become closer relative to
    within-group spread. Synthetic data is always labelled SYNTHETIC.
    """
    rows=[]
    for gap in (0.8,1.5,3.0):
        for seed in range(5):
            rng=np.random.default_rng(seed+17802)
            # Small subgroup acts as a minority in a 10-dimensional embedding.
            ns=[800,500,160,70]
            base=rng.normal(size=(4,10));base/=np.maximum(np.linalg.norm(base,axis=1,keepdims=True),1e-12)
            x=np.vstack([rng.normal(loc=base[j]*gap,scale=0.75,size=(n,10)) for j,n in enumerate(ns)])
            y=np.concatenate([np.repeat(j,n) for j,n in enumerate(ns)])
            order=rng.permutation(len(y));x=x[order];y=y[order]
            x=StandardScaler().fit_transform(x)
            f,level,levels=_finch_auto(x)
            k=KMeans(n_clusters=4,n_init=10,random_state=seed).fit_predict(x)
            w=AgglomerativeClustering(n_clusters=4,linkage='ward').fit_predict(x)
            for name,pred in [('FINCH_auto',f),('KMeans_oracle_k',k),('Ward_oracle_k',w)]:
                metrics=evaluate(x,y,pred)
                rows.append(dict(gap=gap,seed=seed,method=name,n=len(x),k_pred=len(np.unique(pred)),
                                 NMI=metrics['NMI'],ARI=metrics['ARI'],ACC=metrics['ACC']))
    raw=_save(pd.DataFrame(rows),'02_overlap_imbalance_raw.csv')
    summary=raw.groupby(['gap','method'],as_index=False).agg(
       NMI_mean=('NMI','mean'),NMI_sd=('NMI','std'),
       ARI_mean=('ARI','mean'),k_pred_mean=('k_pred','mean'),trials=('seed','count'))
    return raw,_save(summary,'02_overlap_imbalance_summary.csv')


def deep_multiseed(seeds: tuple[int,...] = (11,23,37)) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Check whether pseudo-label deep feature gains persist across MLP seeds.

    This is a small MLP-inspired analogue of paper's deep-clustering experiment,
    not its original network training protocol; labels remain evaluation-only.
    """
    x,y=built_in('digits')
    base,_,_=_finch_auto(x)
    base_score=evaluate(x,y,base)
    rows=[dict(seed=-1,stage='original_features',NMI=base_score['NMI'],ARI=base_score['ARI'],
              ACC=base_score['ACC'],k_pred=len(np.unique(base)))]
    for seed in seeds:
        net=MLPClassifier(hidden_layer_sizes=(64,32),activation='relu',random_state=seed,
                          max_iter=300,batch_size=128,early_stopping=False)
        net.fit(x,base)
        latent=_latent_features(net,x)
        pred,_,_=_finch_auto(latent)
        score=evaluate(latent,y,pred)
        rows.append(dict(seed=seed,stage='pseudolabel_MLP',NMI=score['NMI'],ARI=score['ARI'],
                         ACC=score['ACC'],k_pred=len(np.unique(pred))))
    raw=_save(pd.DataFrame(rows),'03_deep_multiseed_raw.csv')
    summary=raw.groupby('stage',as_index=False).agg(
       NMI_mean=('NMI','mean'),NMI_sd=('NMI','std'),
       ARI_mean=('ARI','mean'),ACC_mean=('ACC','mean'),
       k_pred_mean=('k_pred','mean'),runs=('seed','count'))
    return raw,_save(summary,'03_deep_multiseed_summary.csv')


def fair_runtime_study(repeats: int=3) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Compare core fit times separately from FINCH's optional level selection.

    This avoids presenting FINCH+silhouette overhead as if it were just FINCH,
    while KMeans/Ward are already handed the true class count.
    """
    x0,y0=built_in('digits')
    rows=[]
    for n in (200,500,900,1400):
        for rep in range(repeats):
            rng=np.random.default_rng(8420+rep)
            indices=rng.choice(len(x0),n,replace=False)
            x=x0[indices]
            k=len(np.unique(y0[indices]))
            for method in ('FINCH_build_only','FINCH_build_plus_silhouette','KMeans_oracle_k','Ward_oracle_k'):
                st=perf_counter()
                if method.startswith('FINCH'):
                    h=finch(x)
                    if method.endswith('silhouette'):
                        pred,_=choose_partition_unsupervised(h,x,max_samples=300)
                    else:
                        pred=h.partitions[0]
                elif method=='KMeans_oracle_k':
                    pred=KMeans(n_clusters=k,random_state=rep,n_init=10).fit_predict(x)
                else:
                    pred=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(x)
                rows.append(dict(n=n,rep=rep,method=method,elapsed_seconds=perf_counter()-st,
                                 clusters=len(np.unique(pred))))
    raw=_save(pd.DataFrame(rows),'04_fair_runtime_raw.csv')
    summary=raw.groupby(['n','method'],as_index=False).agg(
         mean_seconds=('elapsed_seconds','mean'),sd_seconds=('elapsed_seconds','std'),
         min_seconds=('elapsed_seconds','min'),trials=('rep','count'))
    _save(pd.DataFrame([dict(python=sys.version.split()[0],os=platform.platform(),
                              numpy=np.__version__) ]),'00_machine_environment.csv')
    return raw,_save(summary,'04_fair_runtime_summary.csv')


def make_rigorous_figures() -> None:
    """Draw original figures from CSV measurements; never copy paper figures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    noise=pd.read_csv(OUT/'01_neighbor_noise_summary.csv')
    fig,ax=plt.subplots(figsize=(7.3,4.2))
    ax.errorbar(noise.sigma,noise.FINCH_NMI_mean,yerr=noise.FINCH_NMI_sd,
                label='FINCH automatic',marker='o',capsize=3)
    ax.plot(noise.sigma,noise.nn_change_mean,label='1st-neighbor changed',marker='s')
    ax.plot(noise.sigma,noise.partition_ARI_mean,label='ARI vs clean assignment',marker='^')
    ax.set(xlabel='Gaussian noise strength',ylabel='Score / proportion',title='Wine: mechanism of instability (20 seeds)')
    ax.grid(alpha=.24);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(OUT/'neighbor_stability.png',dpi=180);plt.close(fig)
    over=pd.read_csv(OUT/'02_overlap_imbalance_summary.csv')
    fig,ax=plt.subplots(figsize=(7.3,4.2))
    for method,part in over.groupby('method'):
        ax.errorbar(part.gap,part.NMI_mean,yerr=part.NMI_sd,label=method,marker='o',capsize=3)
    ax.set(xlabel='Separation between class centers',ylabel='NMI mean +/- SD',title='Synthetic imbalanced clusters (5 seeds)')
    ax.grid(alpha=.24);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(OUT/'overlap_imbalance.png',dpi=180);plt.close(fig)
    timing=pd.read_csv(OUT/'04_fair_runtime_summary.csv')
    fig,ax=plt.subplots(figsize=(7.3,4.2))
    for method,part in timing.groupby('method'):
        ax.plot(part.n,part.mean_seconds,marker='o',label=method)
    ax.set(xlabel='N samples',ylabel='Wall-clock seconds',title='Fit-time and level-choice cost, same machine')
    ax.grid(alpha=.24);ax.legend(fontsize=7);fig.tight_layout()
    fig.savefig(OUT/'fair_runtime.png',dpi=180);plt.close(fig)


def run_everything() -> dict[str, pd.DataFrame]:
    """Run the four additional experiments and return summary tables."""
    results={}
    results['noise_mechanism']=noise_neighbor_mechanism()[1]
    results['overlap_imbalance']=overlap_imbalance_study()[1]
    results['deep_multiseed']=deep_multiseed()[1]
    results['fair_runtime']=fair_runtime_study()[1]
    make_rigorous_figures()
    return results
