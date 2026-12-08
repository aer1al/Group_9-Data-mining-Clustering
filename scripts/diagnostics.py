"""Extra diagnostics: per-level NMI, hierarchy sizes, and small scaling study."""
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import built_in
from src.finch import finch
from src.metrics import evaluate
from src.experiments import RESULT_DIR


def run():
    (RESULT_DIR/'figures').mkdir(parents=True, exist_ok=True)
    records = []
    for name in ('wine','digits'):
        x,y = built_in(name)
        hierarchy = finch(x)
        for l,(labels,k) in enumerate(zip(hierarchy.partitions,hierarchy.cluster_counts),1):
            mm=evaluate(x,y,labels)
            records.append({'dataset':name, 'level':l,'clusters':k,
                            'NMI':mm['NMI'],'ARI':mm['ARI'],'ACC':mm['ACC']})
    df=pd.DataFrame(records)
    df.to_csv(RESULT_DIR/'05_hierarchy_levels.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3.8))
    for name,group in df.groupby('dataset'):
        ax.plot(group['level'],group['NMI'],marker='o',label=name)
    ax.set(xlabel='Hierarchy level (fine to coarse)',ylabel='NMI',title='FINCH across hierarchy levels')
    ax.legend();fig.tight_layout()
    fig.savefig(RESULT_DIR/'figures'/'hierarchy_nmi.png',dpi=175);plt.close(fig)
    x,y = built_in('digits')
    sizes = (250,500,1000,1500)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(x))
    times=[]
    for n in sizes:
        segment=x[perm[:n]]
        trials=[]
        counts=[]
        for repeat in range(3):
            start=perf_counter()
            res=finch(segment)
            trials.append(perf_counter()-start)
            counts.append(len(res.partitions))
        times.append({'samples':n,'median_seconds':float(np.median(trials)),
                      'minimum_seconds':float(np.min(trials)),
                      'maximum_seconds':float(np.max(trials)),
                      'levels':counts[0], 'n_features':segment.shape[1]})
    timing=pd.DataFrame(times)
    timing.to_csv(RESULT_DIR/'06_runtime_scaling.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3.8))
    ax.plot(timing['samples'],timing['median_seconds'],marker='o')
    ax.fill_between(timing['samples'],timing['minimum_seconds'],timing['maximum_seconds'],alpha=.18)
    ax.set(xlabel='Number of Digits samples',ylabel='Seconds (3 runs)',
           title='Brute-force exact NN: observed runtime (single machine)')
    fig.tight_layout();fig.savefig(RESULT_DIR/'figures'/'runtime_scaling.png',dpi=175)
    plt.close(fig)
    print(df.round(3).to_string(index=False))
    print('\nRuntime scaling\n',timing.round(3).to_string(index=False))


if __name__=='__main__':
    run()
