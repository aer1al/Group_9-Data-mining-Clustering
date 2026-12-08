"""Fast smoke checks for new study definitions, without downloading datasets."""
import numpy as np
from src.full_studies import _synthetic_faces, _digit_proxy, PAPER_NMI, _latent_features
from src.finch import finch


def test_table_references_from_paper():
    assert PAPER_NMI['Mice Protein'][0] == 51.64
    assert PAPER_NMI['MNIST 10k CNN'][0] == 97.55
    assert PAPER_NMI['BBTs01'][0] == 89.79


def test_faces_proxy_shapes_labels_and_seed():
    a, y = _synthetic_faces(22, 100, 5)
    b, yy = _synthetic_faces(22, 100, 5)
    assert a.shape == (100, 48)
    assert np.array_equal(a, b)
    assert np.array_equal(y, yy)
    assert len(np.unique(y)) == 5


def test_digit_proxy_seed_and_shapes():
    a, y = _digit_proxy(100, 99)
    b, yy = _digit_proxy(100, 99)
    assert a.shape == (100, 64)
    assert np.array_equal(a, b) and np.array_equal(y, yy)


def test_hierarchy_nested_invariant():
    x,y = _synthetic_faces(10, 80, 4)
    h=finch(x)
    for i in range(len(h.partitions)-1):
        a,b=h.partitions[i],h.partitions[i+1]
        for group in np.unique(a):
            assert len(np.unique(b[a==group])) == 1
    assert all(a>b for a,b in zip(h.cluster_counts,h.cluster_counts[1:]))
