"""Unit tests for leakage-free splitting and multi-label evaluation metrics."""

import numpy as np

from src.metrics import (
    compute_multilabel_metrics,
    make_drug_held_out_split,
    make_pair_disjoint_split,
)


def test_pair_disjoint_split_keeps_ab_and_ba_together():
    a = ["D1", "D2", "D3", "D4", "D5", "D6"]
    b = ["D2", "D1", "D4", "D3", "D6", "D5"]
    tr, te = make_pair_disjoint_split(a, b, test_size=0.33, random_state=42)
    tr_pairs = {tuple(sorted((a[i], b[i]))) for i in tr}
    te_pairs = {tuple(sorted((a[i], b[i]))) for i in te}
    assert tr_pairs.isdisjoint(te_pairs)
    assert len(tr) + len(te) == len(a)


def test_drug_held_out_split_disjoint():
    drugs = ["D1", "D1", "D2", "D3", "D4", "D5"]
    tr, te = make_drug_held_out_split(drugs, test_size=0.25, random_state=42)
    assert {drugs[i] for i in tr}.isdisjoint({drugs[i] for i in te})


def test_compute_multilabel_metrics():
    y_true = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=np.int32)
    y_prob = np.array(
        [[0.9, 0.1, 0.8], [0.2, 0.85, 0.3], [0.7, 0.6, 0.4], [0.1, 0.2, 0.1]],
        dtype=np.float64,
    )
    m = compute_multilabel_metrics(y_true, y_prob)
    assert m["micro_f1"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["hamming_loss"] == 0.0
    assert m["roc_auc_micro"] == 1.0
    assert m["pr_auc_micro"] == 1.0
