"""Unit tests for molecular graph featurization, GNN forward pass, and atom explanations."""

import torch

from src.explain_gnn import explain_combination_gnn_pair
from src.gnn_model import CombinationGNN, IndividualGNN
from src.graph_features import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, collate_graphs, smiles_to_graph

ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
CAFFEINE_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


def test_smiles_to_graph_and_individual_gnn_forward():
    g1 = smiles_to_graph(ASPIRIN_SMILES)
    g2 = smiles_to_graph(CAFFEINE_SMILES)
    assert g1.x.shape[1] == NODE_FEATURE_DIM
    assert g1.edge_attr.shape[1] == EDGE_FEATURE_DIM

    x, ei, ea, batch = collate_graphs([g1, g2])
    model = IndividualGNN(num_labels=5, hidden_dim=32, num_layers=2)
    out = model(x, ei, ea, batch)
    assert out.shape == (2, 5)
    assert torch.isfinite(out).all()


def test_combination_gnn_forward_and_atom_attribution():
    labels = ["Nausea", "Pain", "Anaemia"]
    model = CombinationGNN(num_labels=len(labels), hidden_dim=32, num_layers=2)
    exp = explain_combination_gnn_pair(
        model=model,
        label_names=labels,
        target_adr="Pain",
        smiles_a=ASPIRIN_SMILES,
        smiles_b=CAFFEINE_SMILES,
        top_k=5,
    )
    assert exp["target_adr"] == "Pain"
    assert exp["method"] == "gnn_gradient_x_input"
    assert len(exp["drug_a_top_atoms"]) == 5
    assert len(exp["drug_b_top_atoms"]) == 5
