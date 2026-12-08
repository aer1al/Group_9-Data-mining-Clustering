"""Tests of actual FINCH Eq.(1) semantics and scientific sanity checks."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from src.finch import first_neighbor_indices, links_to_labels, finch
from src.metrics import clustering_accuracy, relative_error


def test_implicit_edges_equal_literal_equation():
    rng=np.random.default_rng(132)
    for n in (3,5,7,15):
        for _ in range(10):
            nn=np.empty(n,dtype=int)
            for i in range(n):nn[i]=rng.choice([j for j in range(n) if j!=i])
            dense=np.zeros((n,n),dtype=int)
            for i in range(n):
                for j in range(n):
                    dense[i,j]=int((j==nn[i]) or (i==nn[j]) or (nn[i]==nn[j]))
            c,labels=connected_components(csr_matrix(dense),directed=False)
            fast=links_to_labels(nn)
            for i in range(n):
                for j in range(n):
                    assert (labels[i]==labels[j])==(fast[i]==fast[j])


def test_partitions_are_nested():
    x=np.random.default_rng(33).normal(size=(90,5))
    result=finch(x)
    for fine,coarse in zip(result.partitions,result.partitions[1:]):
        for cluster in np.unique(fine):
            assert len(np.unique(coarse[fine==cluster]))==1
    assert all(a>b for a,b in zip(result.cluster_counts,result.cluster_counts[1:]))


def test_nearest_neighbor_excludes_self_on_identical_vectors():
    x=np.array([[0.,0.],[0.,0.],[0.,0.],[2.,1.],[3.,2.]])
    idx=first_neighbor_indices(x)
    assert np.all(idx!=np.arange(len(x)))


def test_accuracy_with_more_clusters_than_classes():
    actual=np.array([0,0,0,0,1,1,1,1])
    predicted=np.arange(8)
    assert clustering_accuracy(actual,predicted)==0.25
    assert relative_error(0.6,0.5)==20.0 or abs(relative_error(0.6,0.5)-20.0)<1e-10
