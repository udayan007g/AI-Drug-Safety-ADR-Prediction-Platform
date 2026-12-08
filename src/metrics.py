"""Leakage-free splitting utilities and multi-label evaluation metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Micro/Macro Precision, Recall, F1, ROC-AUC, PR-AUC, and Hamming Loss."""
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    if y_pred is None:
        y_pred_arr = (y_prob_arr >= threshold).astype(np.int32)
    else:
        y_pred_arr = np.asarray(y_pred, dtype=np.int32)

    micro_p = float(precision_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    macro_p = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    micro_r = float(recall_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    macro_r = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    h_loss = float(hamming_loss(y_true_arr, y_pred_arr))

    # Micro ROC-AUC and Micro PR-AUC over flattened binary matrix
    flat_true = y_true_arr.ravel()
    flat_prob = y_prob_arr.ravel()
    if len(np.unique(flat_true)) > 1:
        roc_micro = float(roc_auc_score(flat_true, flat_prob))
        pr_micro = float(average_precision_score(flat_true, flat_prob))
    else:
        roc_micro = None
        pr_micro = None

    # Macro ROC-AUC and Macro PR-AUC across labels with both positive & negative samples
    roc_per_label: list[float] = []
    pr_per_label: list[float] = []
    for j in range(y_true_arr.shape[1]):
        col = y_true_arr[:, j]
        if len(np.unique(col)) > 1:
            roc_per_label.append(float(roc_auc_score(col, y_prob_arr[:, j])))
            pr_per_label.append(float(average_precision_score(col, y_prob_arr[:, j])))

    roc_macro = float(np.mean(roc_per_label)) if roc_per_label else None
    pr_macro = float(np.mean(pr_per_label)) if pr_per_label else None

    return {
        "micro_precision": round(micro_p, 6),
        "macro_precision": round(macro_p, 6),
        "micro_recall": round(micro_r, 6),
        "macro_recall": round(macro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "roc_auc_micro": round(roc_micro, 6) if roc_micro is not None else None,
        "roc_auc_macro": round(roc_macro, 6) if roc_macro is not None else None,
        "pr_auc_micro": round(pr_micro, 6) if pr_micro is not None else None,
        "pr_auc_macro": round(pr_macro, 6) if pr_macro is not None else None,
        "hamming_loss": round(h_loss, 6),
        "test_samples": int(y_true_arr.shape[0]),
        "num_labels": int(y_true_arr.shape[1]),
        "labels_with_both_classes_in_test": len(roc_per_label),
    }


def make_pair_disjoint_split(
    drug_a_ids: Sequence[Any],
    drug_b_ids: Sequence[Any],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split drug pairs into train/test such that (A, B) and (B, A) stay in the same fold."""
    groups = [
        "||".join(sorted((str(a), str(b))))
        for a, b in zip(drug_a_ids, drug_b_ids)
    ]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    indices = np.arange(len(groups))
    train_idx, test_idx = next(splitter.split(indices, groups=groups))
    return train_idx, test_idx


def make_drug_held_out_split(
    drug_ids: Sequence[Any],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split records by unique drug ID so test drugs are completely unseen during training."""
    groups = [str(d) for d in drug_ids]
    unique_count = len(set(groups))
    if unique_count < 2:
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        indices = np.arange(len(groups))
        return next(splitter.split(indices))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    indices = np.arange(len(groups))
    train_idx, test_idx = next(splitter.split(indices, groups=groups))
    return train_idx, test_idx
