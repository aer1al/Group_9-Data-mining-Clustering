r"""Kiểm chứng FINCH Group_9 với gói tham chiếu trên dữ liệu Mice Protein.

Chạy tại thư mục Group_9 (PowerShell):
 .\.venv\Scripts\python.exe -m pip install --no-deps finch-clust==0.2.3
 .\.venv\Scripts\python.exe -m scripts.verify_mice_reference

File này chỉ đọc data/external/Data_Cortex_Nuclear.csv và ghi results/*.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from finch import FINCH
from src.finch import finch as group_finch


def main():
    p = Path('data/external/Data_Cortex_Nuclear.csv')
    if not p.is_file():
        raise FileNotFoundError(f'Khong tim thay {p}. Chay scripts.download_datasets truoc.')
    df = pd.read_csv(p)
    data = df.loc[:, df.columns.str.endswith('_N')].apply(pd.to_numeric, errors='coerce')
    mask = data.isna().sum(axis=1) <= 5
    data = data.loc[mask]
    y = df.loc[mask, ['Genotype', 'Treatment', 'Behavior']].astype(str).agg('|'.join,axis=1).to_numpy()
    X = SimpleImputer(strategy='median').fit_transform(data)
    datasets = {
        'median_raw': X,
        'median_standard': StandardScaler().fit_transform(X),
    }
    matches=[]
    k8=[]
    for prep, X in datasets.items():
        own=group_finch(X,metric='cosine')
        c, _, req=FINCH(X,distance='cosine',req_clust=8,ensure_early_exit=True,verbose=False)
        c=np.asarray(c)
        if c.ndim==1: c=c[:,None]
        if len(own.partitions)!=c.shape[1]:
            raise AssertionError(f'Khac so cap FINCH ({prep})')
        for j, own_lab in enumerate(own.partitions):
            ari=adjusted_rand_score(own_lab,c[:,j]); k=np.unique(own_lab).size
            matches.append(dict(preprocessing=prep, level=j+1, clusters=k,
                ARI_own_vs_reference=ari, exactly_equal_up_to_permutation=bool(np.isclose(ari,1))))
            print(f'{prep} cap {j+1}: k={k}; ARI={ari:.6f}')
        if req is not None:
            req=np.asarray(req).ravel()
            nm=normalized_mutual_info_score(y,req)
            k8.append(dict(preprocessing=prep,method='FINCH_reference_requested_8',
                n=len(y),pred_k=np.unique(req).size,NMI=nm))
            print(f'{prep} requested k=8: NMI={nm:.6f}')
    out=Path('results');out.mkdir(exist_ok=True)
    pd.DataFrame(matches).to_csv(out/'mice_implementation_validation_rerun.csv',index=False)
    pd.DataFrame(k8).to_csv(out/'mice_requested_8_rerun.csv',index=False)
    print('Da luu ket qua vao results/*.csv')


if __name__=='__main__':
    main()
