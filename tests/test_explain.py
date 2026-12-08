"""Unit tests for SHAP TreeExplainer attribution splitting across Drug A and Drug B."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from src.explain import explain_combination_pair
from src.features import pair_smiles_to_morgan_fp

ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
CAFFEINE_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
IBUPROFEN_SMILES = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
METFORMIN_SMILES = "CN(C)C(=N)NC(=N)N"


def _build_toy_dataset():
    x1 = pair_smiles_to_morgan_fp(ASPIRIN_SMILES, CAFFEINE_SMILES, dtype=np.float32)
    x2 = pair_smiles_to_morgan_fp(IBUPROFEN_SMILES, METFORMIN_SMILES, dtype=np.float32)
    x3 = pair_smiles_to_morgan_fp(ASPIRIN_SMILES, METFORMIN_SMILES, dtype=np.float32)
    x4 = pair_smiles_to_morgan_fp(IBUPROFEN_SMILES, CAFFEINE_SMILES, dtype=np.float32)
    X = np.vstack([x1, x2, x3, x4])
    Y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int32)
    return X, Y


def test_explain_multioutput_classifier():
    X, Y = _build_toy_dataset()
    labels = ["Nausea", "Headache"]
    model = MultiOutputClassifier(RandomForestClassifier(n_estimators=10, random_state=42)).fit(X, Y)

    res = explain_combination_pair(
        model=model,
        label_names=labels,
        target_adr="Nausea",
        smiles_a=ASPIRIN_SMILES,
        smiles_b=CAFFEINE_SMILES,
        top_k=5,
    )
    assert res["target_adr"] == "Nausea"
    assert len(res["drug_a_top_bits"]) == 5
    assert len(res["drug_b_top_bits"]) == 5
    assert all(0 <= b["vector_index"] < 1024 for b in res["drug_a_top_bits"])
    assert all(1024 <= b["vector_index"] < 2048 for b in res["drug_b_top_bits"])


def test_explain_native_multioutput_rf():
    X, Y = _build_toy_dataset()
    labels = ["Nausea", "Headache"]
    model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, Y)

    res = explain_combination_pair(
        model=model,
        label_names=labels,
        target_adr="Headache",
        smiles_a=IBUPROFEN_SMILES,
        smiles_b=METFORMIN_SMILES,
        top_k=5,
    )
    assert res["target_adr"] == "Headache"
    assert len(res["drug_a_top_bits"]) == 5
    assert len(res["drug_b_top_bits"]) == 5
