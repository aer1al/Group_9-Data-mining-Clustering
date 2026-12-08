"""Small offline benchmarks and OPTIONAL public data from original paper.
No training labels are used to compute unsupervised features or fit FINCH.
"""
from pathlib import Path
from urllib.request import urlretrieve
import zipfile
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_digits, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]


def built_in(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return reproducible offline dataset, standardized for fair distances."""
    sources = {'wine': load_wine, 'digits': load_digits,
               'breast_cancer': load_breast_cancer}
    if name not in sources:
        raise ValueError(f'Unknown offline dataset: {name}')
    ds = sources[name]()
    x = StandardScaler().fit_transform(ds.data.astype(float))
    return x, np.asarray(ds.target)


def original_mice(root: Path = ROOT) -> tuple[np.ndarray, np.ndarray]:
    """Read original UCI mice cortex protein data; download first via script.

    Eight labels are the genotype x treatment x behavior combinations.
    The paper reports 1,077 samples; any preprocessing difference is explicitly
    reported by experiments, rather than silently forcing 1,077 rows.
    """
    path = root / 'data' / 'external' / 'Data_Cortex_Nuclear.csv'
    if not path.exists():
        raise FileNotFoundError(f'Mice data missing: {path}')
    frame = pd.read_csv(path)
    features = frame.loc[:, frame.columns.str.endswith('_N')].apply(pd.to_numeric, errors='coerce')
    target_cols = ['Genotype', 'Treatment', 'Behavior']
    if any(t not in frame.columns for t in target_cols):
        raise ValueError('Missing Mice class labels')
    labels = frame[target_cols].astype(str).agg('|'.join, axis=1).to_numpy()
    x = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(features))
    return x, labels


def original_mnist(root: Path = ROOT, n_samples: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    """Read test split MNIST10k raw PIXELS (not paper's CNN features)."""
    path = root / 'data' / 'external' / 'mnist.npz'
    if not path.exists():
        raise FileNotFoundError(f'MNIST data missing: {path}')
    data = np.load(path)
    x = data['x_test'].reshape(10000, -1)[:n_samples].astype('float32')/255.
    y = data['y_test'][:n_samples]
    return x, y


def download_original_data(root: Path = ROOT, only: str = 'both') -> None:
    """Download the UCI Mice CSV (public mirror) and/or MNIST test raw pixels.

    Args:
        root: Project directory.
        only: 'mice', 'mnist' or 'both'. Requires Internet when invoked.

    The source of the Mice data is the UCI Mice Protein Expression dataset
    (ID 342). Github URL is a *mirror of data*, not FINCH algorithm code.
    Data representation and imputation may differ from Sarfraz et al. 2019.
    """
    if only not in ('mice','mnist','both'):
        raise ValueError("only must be 'mice', 'mnist' or 'both'")
    dest=root/'data'/'external'
    dest.mkdir(parents=True, exist_ok=True)
    if only in ('mice','both'):
        path=dest/'Data_Cortex_Nuclear.csv'
        url='https://raw.githubusercontent.com/abidlabs/contrastive/master/experiments/datasets/Data_Cortex_Nuclear.csv'
        if not path.exists():
            print('Downloading UCI Mice public CSV mirror:',url)
            urlretrieve(url, path)
        frame=pd.read_csv(path)
        if len(frame)<1000 or 'Genotype' not in frame.columns:
            raise ValueError('Mice CSV failed integrity / column checks')
        print('Mice data ready:',len(frame),'rows')
    if only in ('mnist','both'):
        path=dest/'mnist.npz'
        url='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
        if not path.exists():
            print('Downloading MNIST raw images:',url)
            urlretrieve(url,path)
        with np.load(path) as z:
            assert z['x_test'].shape[0]==10000
        print('MNIST raw pixel test split ready')
    print('Original-data preparation finished. Paper CNN features NOT included.')
