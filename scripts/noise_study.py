"""Unsupervised robustness probe under deterministic Gaussian feature noise."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.data import built_in
from src.finch import finch, choose_partition_unsupervised
from src.metrics import evaluate
from src.experiments import RESULT_DIR


def run():
    x,y=built_in('wine')
    rng=np.random.default_rng(2026)
    # A fixed draw scaled by sigma isolates noise intensity across conditions.
    z=rng.normal(0,1,x.shape)
    rows=[]
    for sigma in (0., .1, .3, .5, 1.):
        xx=x+sigma*z
        hierarchy=finch(xx)
        labels,idx=choose_partition_unsupervised(hierarchy,xx)
        scores=evaluate(xx,y,labels)
        rows.append({'sigma':sigma,'selected_level':idx+1,'pred_k':len(np.unique(labels)),
                     'NMI':scores['NMI'],'ARI':scores['ARI'],'ACC':scores['ACC']})
    df=pd.DataFrame(rows)
    RESULT_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULT_DIR/'07_noise_sensitivity.csv',index=False)
    print(df.round(3).to_string(index=False))


if __name__=='__main__':
    run()
