"""Reproduce paper Table 2 FINCH entries and Figure 3 on distributed author data.
No original FINCH implementation is imported. No proxy substitution is allowed.
"""
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from src.finch import finch, refine_to_k, finch_distance_guard
from src.metrics import clustering_accuracy
from src.data import ROOT

SOURCES = ('ssarfraz/FINCH-Clustering', 'QinghaiZheng1992/FINCH-Clustering-OLD')
SPECS = {'mice': (1077, 77, 8, 51.64), 'mnist10k': (10000, 4096, 10, 97.55), 'stl10': (13000, 2048, 10, 85.05)}
PAPER_COUNTS = {'mice': [351, 106, 24, 8, 4, 3], 'stl10': [2061, 177, 37, 10, 2]}

def request(url):
    return urlopen(Request(url, headers={'User-Agent': 'Group9-FINCH-reproduction'}), timeout=120)

def download(url, dest):
    if dest.is_file() and dest.stat().st_size > 128:
        return
    tmp = dest.with_suffix(dest.suffix + '.part')
    try:
        with request(url) as inp, tmp.open('wb') as out:
            shutil.copyfileobj(inp, out)
        with tmp.open('rb') as f:
            if f.read(100).startswith(b'version https://git-lfs.github.com/spec'):
                raise ValueError('Git LFS pointer, not the dataset')
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)

def matches(path, name):
    key = ''.join(c for c in path.lower() if c.isalnum())
    return ('mice' in key if name == 'mice' else 'mnist' in key and '10k' in key if name == 'mnist10k' else 'stl10' in key)

def iter_mat_arrays(path, n, d):
    """Read ordinary MATLAB files and HDF5-based MATLAB v7.3 files."""
    import h5py
    if not h5py.is_hdf5(str(path)):
        yield from loadmat(path).items()
        return
    with h5py.File(path, 'r') as f:
        candidates = []
        def visit(key, obj):
            if not isinstance(obj, h5py.Dataset) or key.startswith('#'):
                return
            if not np.issubdtype(obj.dtype, np.number):
                return
            if obj.shape in ((n, d), (d, n)) or obj.size == n:
                candidates.append(key)
        f.visititems(visit)
        for key in candidates:
            yield key, np.asarray(f[key][()])


def read_arrays(paths, name):
    n, d, k, _ = SPECS[name]
    features, labels = [], []
    for path in paths:
        for key, value in iter_mat_arrays(path, n, d):
            if key.startswith('__') or not isinstance(value, np.ndarray):
                continue
            if value.shape in ((n,d),(d,n)) and np.issubdtype(value.dtype, np.number):
                features.append(value if value.shape == (n,d) else value.T)
            if value.size == n and np.issubdtype(value.dtype, np.number):
                v = value.ravel()
                if np.isfinite(v).all() and np.unique(v).size == k:
                    labels.append(v)
    if len(features) != 1 or not labels:
        raise ValueError(f'{name}: expected one {n}x{d} feature matrix and {k}-class labels')
    if any(not np.array_equal(labels[0], v) for v in labels[1:]):
        raise ValueError('Ambiguous ground-truth labels')
    x, y = features[0], labels[0]
    if not np.isfinite(x).all():
        raise ValueError('Author data contains non-finite features; do not silently impute')
    return x, y

def author_data(name, root=ROOT):
    if name not in SPECS:
        raise ValueError(name)
    dest = root/'data'/'external'/'author_finch'/name
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest/'source.json'
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding='utf-8'))
        paths = [dest/f['file'] for f in info['files']]
        if all(p.is_file() and digest(p)==f['sha256'] for p,f in zip(paths,info['files'])):
            return (*read_arrays(paths,name), info)
        for p, f in zip(paths, info['files']):
            if p.is_file() and digest(p) != f['sha256']:
                p.unlink()
    errors = []
    for repo in SOURCES:
        try:
            with request(f'https://api.github.com/repos/{repo}/commits/master') as r:
                rev = json.load(r)['sha']
            with request(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1') as r:
                tree = json.load(r)
            files = [t['path'] for t in tree['tree'] if t['path'].lower().startswith('data/') and t['path'].lower().endswith('.mat') and matches(t['path'],name)]
            if not files:
                raise FileNotFoundError(f'No matching MAT files in {repo}')
            paths, records = [], []
            for i, remote in enumerate(files):
                local = dest/f'{repo.split("/")[0]}_{rev[:12]}_{i}_{Path(remote).name}'
                encoded = quote(remote, safe='/')
                urls = [f'https://media.githubusercontent.com/media/{repo}/{rev}/{encoded}', f'https://raw.githubusercontent.com/{repo}/{rev}/{encoded}']
                for url in urls:
                    try:
                        download(url,local)
                        break
                    except Exception as exc:
                        last = exc
                else:
                    raise last
                paths.append(local)
                records.append({'file':local.name,'url':url,'sha256':digest(local)})
            x,y = read_arrays(paths,name)
            info = {'repository':repo,'revision':rev,'dataset':name,'files':records}
            manifest.write_text(json.dumps(info,indent=2),encoding='utf-8')
            return x,y,info
        except Exception as exc:
            errors.append(f'{repo}: {exc}')
    raise RuntimeError(f'Author data {name} unavailable or failed validation. No proxy used. '+ ' | '.join(errors))

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def compute(name, root=ROOT):
    x,y,info = author_data(name,root)
    n,d,k,paper = SPECS[name]
    # Small Mice benchmark uses the historical MATLAB distance guard.
    # MNIST-10K and STL-10 retain their original verified protocol.
    if name == 'mice':
        result = finch_distance_guard(x, metric='cosine')
        protocol = 'historical MATLAB distance guard (independent implementation)'
    else:
        result = finch(x,metric='cosine')
        protocol = 'original independent FINCH (unpruned)'
    rows=[]
    for i, labels in enumerate(result.partitions,1):
        count = len(np.unique(labels))
        # Cluster purity (many-to-one) is the paper's merge-quality measure.
        purity=sum(np.unique(y[labels==c],return_counts=True)[1].max() for c in np.unique(labels))/len(y)
        ref = PAPER_COUNTS.get(name,[])
        rows.append({'dataset':name,'level':i,'clusters':count,'reference_clusters':ref[i-1] if i<=len(ref) else np.nan,
                     'NMI_percent':100*normalized_mutual_info_score(y,labels), 'purity_percent':100*purity,
                     'ACC_Hungarian_percent':100*clustering_accuracy(y,labels),'ARI':adjusted_rand_score(y,labels)})
    if k in result.cluster_counts:
        lab=result.partitions[result.cluster_counts.index(k)]
        selection='natural partition with target k'
    elif any(c>=k for c in result.cluster_counts):
        i=max(i for i,c in enumerate(result.cluster_counts) if c>=k)
        lab=refine_to_k(x,result.partitions[i],k,metric='cosine')
        selection='requested k (oracle), not natural partition'
    else:
        raise RuntimeError(f'{name}: no partition can be refined to k={k}')
    score=100*normalized_mutual_info_score(y,lab)
    summary=pd.DataFrame([{'dataset':name,'n':n,'d':d,'k':k,'selection':selection,'NMI_percent':score,'paper_NMI_percent':paper,
                           'absolute_gap_percentage_points':abs(score-paper),'ARI':adjusted_rand_score(y,lab),
                           'ACC_Hungarian_percent':100*clustering_accuracy(y,lab),'source':info['repository'],'revision':info['revision'],'protocol':protocol}])
    out=root/'results'/'paper_reproduction';out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(out/f'{name}_table2.csv',index=False)
    hierarchy=pd.DataFrame(rows);hierarchy.to_csv(out/f'{name}_hierarchy.csv',index=False)
    return summary,hierarchy

def run(names=('mice','mnist10k','stl10'), root=ROOT):
    summaries,hierarchies,errors=[],[],[]
    for name in names:
        try:
            a,b=compute(name,root);summaries.append(a);hierarchies.append(b)
        except Exception as exc:
            errors.append({'dataset':name,'error':str(exc)});print(f'{name}: {exc}',flush=True)
    out=root/'results'/'paper_reproduction';out.mkdir(parents=True,exist_ok=True)
    a=pd.concat(summaries,ignore_index=True) if summaries else pd.DataFrame()
    b=pd.concat(hierarchies,ignore_index=True) if hierarchies else pd.DataFrame()
    a.to_csv(out/'table2.csv',index=False);b.to_csv(out/'figure3.csv',index=False)
    pd.DataFrame(errors,columns=['dataset','error']).to_csv(out/'errors.csv',index=False)
    if len(b):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for name,g in b.groupby('dataset'):
            ax[0].plot(g.level,g.clusters,'o-',label=name)
            ax[1].plot(g.clusters,g.purity_percent,'o-',label=name)
        ax[0].set(yscale='log',xlabel='Level',ylabel='Clusters');ax[1].set(xscale='log',xlabel='Clusters',ylabel='Purity (%)');ax[1].invert_xaxis()
        for axis in ax: axis.legend();axis.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'figure3.png',dpi=180);plt.close(fig)
    return a,b,errors

if __name__=='__main__':
    a,b,errors=run();print(a.to_string(index=False));print(b.to_string(index=False))
    if len(a)<2 or not any(name in set(b.get('dataset',[])) for name in ('mice','mnist10k')):
        raise SystemExit('Need at least two author datasets and a Figure 3 dataset; inspect results/paper_reproduction/errors.csv')
