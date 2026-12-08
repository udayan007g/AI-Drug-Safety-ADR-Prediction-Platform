"""SHAP TreeExplainer attribution pipeline for Drug-Combination Random Forest models."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap

from src.features import (
    MORGAN_NBITS,
    MORGAN_RADIUS,
    get_morgan_bit_environments,
    pair_smiles_to_morgan_fp,
)


def _extract_positive_shap_vector(
    shap_values: Any,
    expected_value: Any,
    n_features: int,
    label_idx: int,
    n_labels: int,
    is_single_label_estimator: bool,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP TreeExplainer outputs across sklearn/shap versions."""
    if isinstance(shap_values, list):
        # Older SHAP / list-of-outputs format
        if is_single_label_estimator:
            arr = np.asarray(shap_values[1] if len(shap_values) == 2 else shap_values[0])
            vec = arr[0] if arr.ndim == 2 else arr
            base = (
                float(expected_value[1])
                if isinstance(expected_value, (list, tuple, np.ndarray)) and len(expected_value) == 2
                else float(np.ravel(expected_value)[0])
            )
            return vec.astype(float), base
        # Multi-output list: either 2 * n_labels or n_labels
        if len(shap_values) == 2 * n_labels:
            arr = np.asarray(shap_values[label_idx * 2 + 1])
            vec = arr[0] if arr.ndim == 2 else arr
            base = float(np.ravel(expected_value)[label_idx * 2 + 1])
            return vec.astype(float), base
        arr = np.asarray(shap_values[label_idx])
        vec = arr[0] if arr.ndim == 2 else arr
        base = float(np.ravel(expected_value)[label_idx])
        return vec.astype(float), base

    arr = np.asarray(shap_values)
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] == n_features:
        last_dim = arr.shape[2]
        if is_single_label_estimator or last_dim == 2:
            pos_col = 1 if last_dim >= 2 else 0
            vec = arr[0, :, pos_col]
            ev = np.ravel(expected_value)
            base = float(ev[pos_col]) if len(ev) > pos_col else float(ev[0])
            return vec.astype(float), base
        if last_dim == 2 * n_labels:
            pos_col = label_idx * 2 + 1
            vec = arr[0, :, pos_col]
            ev = np.ravel(expected_value)
            base = float(ev[pos_col]) if len(ev) > pos_col else float(ev[0])
            return vec.astype(float), base
        if last_dim == n_labels:
            vec = arr[0, :, label_idx]
            ev = np.ravel(expected_value)
            base = float(ev[label_idx]) if len(ev) > label_idx else float(ev[0])
            return vec.astype(float), base

    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == n_features:
        # Shape: (1, n_features, n_labels, 2) or (1, n_features, 2, n_labels)
        if arr.shape[2] == n_labels and arr.shape[3] == 2:
            vec = arr[0, :, label_idx, 1]
        elif arr.shape[2] == 2 and arr.shape[3] == n_labels:
            vec = arr[0, :, 1, label_idx]
        else:
            raise ValueError(f"Unsupported 4D SHAP output shape: {arr.shape}")
        ev = np.ravel(expected_value)
        base = float(ev[label_idx * 2 + 1]) if len(ev) == 2 * n_labels else float(ev[0])
        return vec.astype(float), base

    if arr.ndim == 2 and arr.shape == (1, n_features):
        return arr[0].astype(float), float(np.ravel(expected_value)[0])

    raise ValueError(f"Unsupported SHAP output shape {arr.shape} for n_features={n_features}, n_labels={n_labels}")


def explain_combination_pair(
    model: Any,
    label_names: list[str],
    target_adr: str,
    smiles_a: str,
    smiles_b: str,
    top_k: int = 10,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
    explainer_cache: dict[int, shap.TreeExplainer] | None = None,
) -> dict[str, Any]:
    """Compute SHAP TreeExplainer attributions split by Drug A (0..1023) and Drug B (1024..2047).

    Returns top contributing bits per drug along with RDKit bit-environment / candidate
    substructure annotations and explicit collision/folding notes.
    """
    if target_adr not in label_names:
        raise ValueError(f"Unknown target ADR '{target_adr}'. Available labels: {len(label_names)}")

    label_idx = label_names.index(target_adr)
    x_pair = pair_smiles_to_morgan_fp(smiles_a, smiles_b, radius=radius, n_bits=n_bits, dtype=np.float32)
    x_2d = x_pair.reshape(1, -1)

    has_per_label_estimators = hasattr(model, "estimators_") and len(model.estimators_) == len(label_names)
    if has_per_label_estimators:
        estimator = model.estimators_[label_idx]
        cache_key = label_idx
        is_single_label = True
        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(x_2d)
            if estimator.classes_.tolist() == [0, 1]:
                pred_score = float(probs[0, 1])
            elif 1 in estimator.classes_:
                pos_idx = int(np.where(estimator.classes_ == 1)[0][0])
                pred_score = float(probs[0, pos_idx])
            else:
                pred_score = 0.0
        else:
            pred_score = float(estimator.predict(x_2d)[0])
    else:
        estimator = model
        cache_key = -1
        is_single_label = False
        probs = model.predict_proba(x_2d)
        if isinstance(probs, list):
            p = np.asarray(probs[label_idx])
            pred_score = float(p[0, 1]) if p.shape[1] > 1 else float(p[0, 0])
        else:
            p = np.asarray(probs)
            pred_score = float(p[0, label_idx])

    if explainer_cache is not None and cache_key in explainer_cache:
        explainer = explainer_cache[cache_key]
    else:
        explainer = shap.TreeExplainer(estimator)
        if explainer_cache is not None:
            explainer_cache[cache_key] = explainer

    raw_shap = explainer.shap_values(x_2d, check_additivity=False)
    shap_vec, base_value = _extract_positive_shap_vector(
        raw_shap,
        explainer.expected_value,
        n_features=x_2d.shape[1],
        label_idx=label_idx,
        n_labels=len(label_names),
        is_single_label_estimator=is_single_label,
    )

    shap_a = shap_vec[:n_bits]
    shap_b = shap_vec[n_bits : 2 * n_bits]
    bits_a = x_pair[:n_bits]
    bits_b = x_pair[n_bits : 2 * n_bits]

    top_idx_a = np.argsort(-np.abs(shap_a))[:top_k].tolist()
    top_idx_b = np.argsort(-np.abs(shap_b))[:top_k].tolist()

    envs_a = get_morgan_bit_environments(smiles_a, top_idx_a, radius=radius, n_bits=n_bits)
    envs_b = get_morgan_bit_environments(smiles_b, top_idx_b, radius=radius, n_bits=n_bits)

    def _format_contributions(
        indices: list[int],
        shap_slice: np.ndarray,
        fp_slice: np.ndarray,
        envs: dict[int, dict[str, Any]],
        vector_offset: int,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for bit_idx in indices:
            val = float(shap_slice[bit_idx])
            env = envs[bit_idx]
            items.append(
                {
                    "bit_index": int(bit_idx),
                    "vector_index": int(vector_offset + bit_idx),
                    "bit_value": int(fp_slice[bit_idx]),
                    "shap_value": round(val, 6),
                    "abs_shap_value": round(abs(val), 6),
                    "direction": "increases_score" if val >= 0 else "decreases_score",
                    "bit_present": env["bit_present"],
                    "occurrence_count": env["occurrence_count"],
                    "collision_or_multi_occurrence": env["collision_or_multi_occurrence"],
                    "candidate_substructures": env["candidate_substructures"],
                    "note": env["note"],
                }
            )
        return items

    return {
        "target_adr": target_adr,
        "predicted_score": round(pred_score, 6),
        "base_value": round(base_value, 6),
        "drug_a_total_shap": round(float(np.sum(shap_a)), 6),
        "drug_b_total_shap": round(float(np.sum(shap_b)), 6),
        "drug_a_abs_shap_sum": round(float(np.sum(np.abs(shap_a))), 6),
        "drug_b_abs_shap_sum": round(float(np.sum(np.abs(shap_b))), 6),
        "drug_a_top_bits": _format_contributions(top_idx_a, shap_a, bits_a, envs_a, vector_offset=0),
        "drug_b_top_bits": _format_contributions(top_idx_b, shap_b, bits_b, envs_b, vector_offset=n_bits),
        "methodology_note": (
            "Attributions are computed via shap.TreeExplainer over the concatenated 2,048-bit "
            "Morgan fingerprint [Drug A: 0-1023 || Drug B: 1024-2047]. SHAP values quantify "
            "model feature attribution rather than biological causality, and 1,024-bit hashed "
            "Morgan bits may exhibit bit folding/collisions across distinct substructures."
        ),
    }
