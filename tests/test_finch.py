"""Unit tests for mathematical invariants and accuracy implementation."""
import numpy as np
import pytest
from src.finch import (finch, first_neighbor_indices, links_to_labels,
                       representative_points, refine_to_k)
from src.metrics import clustering_accuracy, relative_error


def test_nn_skips_self_with_duplicates():
    x = np.array([[0.,0.], [0.,0.], [5.,5.], [6.,6.]])
    nn = first_neighbor_indices(x)
    assert np.all(nn != np.arange(len(nn)))


def test_equation_1_and_shared_neighbor_transitivity():
    nn = np.array([1, 0, 1, 4, 3, 4])
    labels = links_to_labels(nn)
    assert len(np.unique(labels)) == 2
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1


def test_hierarchical_nesting_and_decreasing_counts():
    rng = np.random.default_rng(42)
    x = np.r_[rng.normal(-3, .1, (35,2)), rng.normal(3, .1, (35,2))]
    result = finch(x)
    assert all(a > b for a,b in zip(result.cluster_counts,result.cluster_counts[1:]))
    for old,new in zip(result.partitions,result.partitions[1:]):
        for c in np.unique(old):
            assert len(np.unique(new[old==c])) == 1


def test_k_refinement_count():
    x = np.array([[0,0], [0,.1],[3,3],[3,3.1],[9,9],[9,9.1]],float)
    initial = np.arange(6)
    refined = refine_to_k(x, initial, 3)
    assert len(np.unique(refined)) == 3


def test_hungarian_accuracy_permuted_labels():
    assert clustering_accuracy([0,0,1,1], [9,9,4,4]) == 1.
    assert clustering_accuracy([0,0,1,1], [9,9,4,5]) == .75


def test_relative_error():
    assert relative_error(80, 100) == 20


def test_bad_values_and_invalid_k():
    with pytest.raises(ValueError): finch(np.array([[1,np.nan],[2,0]]))
    with pytest.raises(ValueError): refine_to_k(np.ones((3,2)),np.arange(3),4)
