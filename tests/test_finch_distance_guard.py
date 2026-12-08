import numpy as np
from src.finch import _guarded_edges, finch_distance_guard


def test_guarded_graph_preserves_shared_neighbor_edges():
    x = np.array([[0.], [1.], [2.]])
    d, edges = _guarded_edges(x, 'euclidean')
    assert edges[0, 2] and edges[2, 0]
    assert d[edges].max() == 2
    assert not np.diag(edges).any()


def test_distance_guard_preserves_separated_pairs():
    x = np.array([[0.], [.1], [10.], [10.1], [30.], [30.1]])
    result = finch_distance_guard(x, metric='euclidean')
    assert result.cluster_counts == [3]
    labels = result.partitions[0]
    assert all(labels[i] == labels[i+1] for i in (0, 2, 4))
    assert len(np.unique(labels)) == 3
