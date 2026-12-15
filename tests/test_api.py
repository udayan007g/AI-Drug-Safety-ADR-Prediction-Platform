"""API smoke and contract tests for the Explainable ADR Prediction Platform."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_frontend_and_health():
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Explainable AI Drug–Drug Interaction" in r_root.text
    assert "not" in r_root.text.lower() and "clinical risk probabilities" in r_root.text.lower()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert health["individual_model_ready"] is True
    assert health["combination_model_ready"] is True
    assert health["metrics_ready"] is True


def test_get_drugs_search():
    r = client.get("/api/drugs?q=aspirin&limit=20")
    assert r.status_code == 200
    body = r.json()
    assert body["total_catalog_count"] > 0
    assert body["matched_count"] >= 1
    hit = body["drugs"][0]
    assert hit["drug_id"]
    assert hit["drug_name"]
    assert hit["smiles"]


def test_predict_single():
    r_drugs = client.get("/api/drugs?q=aspirin&limit=5")
    asp = r_drugs.json()["drugs"][0]

    r = client.post("/api/predict/single", json={"drug": asp["drug_id"], "top_n": 15})
    assert r.status_code == 200
    data = r.json()
    assert data["drug_id"] == asp["drug_id"]
    assert "<svg" in data["molecule_svg"]
    assert data["fingerprint_bits"] == 1024
    assert data["active_bits"] > 0
    assert len(data["predictions"]) == 15
    scores = [p["score"] for p in data["predictions"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_predict_cold_start_valid_and_invalid_smiles():
    r_valid = client.post(
        "/api/predict/cold-start",
        json={"smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "top_n": 10},
    )
    assert r_valid.status_code == 200
    valid_data = r_valid.json()
    assert valid_data["valid_smiles"] is True
    assert valid_data["canonical_smiles"]
    assert valid_data["fingerprint_bits"] == 1024
    assert len(valid_data["predictions"]) == 10

    r_invalid = client.post(
        "/api/predict/cold-start",
        json={"smiles": "INVALID_SMILES_((("},
    )
    assert r_invalid.status_code == 400
    assert "Invalid SMILES" in r_invalid.json()["detail"]

    r_empty = client.post("/api/predict/cold-start", json={"smiles": "   "})
    assert r_empty.status_code == 400


def test_predict_combination_and_shap_explanation():
    drugs = client.get("/api/drugs?limit=10").json()["drugs"]
    drug_a = drugs[0]
    drug_b = drugs[1]

    r_same = client.post(
        "/api/predict/combination",
        json={"drug_a": drug_a["drug_id"], "drug_b": drug_a["drug_id"]},
    )
    assert r_same.status_code == 400

    r_combo = client.post(
        "/api/predict/combination",
        json={"drug_a": drug_a["drug_id"], "drug_b": drug_b["drug_id"], "top_n": 10},
    )
    assert r_combo.status_code == 200
    combo = r_combo.json()
    assert combo["fingerprint_bits"] == 2048
    assert len(combo["predictions"]) == 10
    top_adr = combo["predictions"][0]["adr"]

    r_shap = client.post(
        "/api/explain/combination",
        json={
            "drug_a": drug_a["drug_id"],
            "drug_b": drug_b["drug_id"],
            "target_adr": top_adr,
            "top_k": 6,
        },
    )
    assert r_shap.status_code == 200
    exp_body = r_shap.json()
    assert "<svg" in exp_body["drug_a_svg"]
    assert "<svg" in exp_body["drug_b_svg"]
    exp = exp_body["explanation"]
    assert exp["target_adr"] == top_adr
    assert len(exp["drug_a_top_bits"]) == 6
    assert len(exp["drug_b_top_bits"]) == 6
    assert all(0 <= b["vector_index"] < 1024 for b in exp["drug_a_top_bits"])
    assert all(1024 <= b["vector_index"] < 2048 for b in exp["drug_b_top_bits"])
    assert "collision" in exp["methodology_note"].lower() or "folding" in exp["methodology_note"].lower()


def test_get_metrics():
    r = client.get("/api/metrics")
    assert r.status_code == 200
    metrics = r.json()
    assert "datasets" in metrics
    assert "models" in metrics
    assert "evaluations" in metrics
    for split_key in [
        "individual_drug_held_out",
        "combination_pair_disjoint",
        "combination_drug_held_out",
        "individual_gnn_held_out",
        "combination_gnn_pair_disjoint",
    ]:
        assert split_key in metrics["evaluations"]
        block = metrics["evaluations"][split_key]
        for metric_name in [
            "micro_precision",
            "macro_precision",
            "micro_recall",
            "macro_recall",
            "micro_f1",
            "macro_f1",
            "roc_auc_micro",
            "pr_auc_micro",
            "hamming_loss",
        ]:
            assert metric_name in block


def test_gnn_endpoints():
    drugs = client.get("/api/drugs?limit=5").json()["drugs"]
    d0, d1 = drugs[0], drugs[1]

    r_single = client.post("/api/predict/single", json={"drug": d0["drug_id"], "model_type": "gnn", "top_n": 10})
    assert r_single.status_code == 200
    assert r_single.json()["model_type"] == "gnn"
    assert len(r_single.json()["predictions"]) == 10

    r_cold = client.post(
        "/api/predict/cold-start",
        json={"smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "model_type": "gnn", "top_n": 10},
    )
    assert r_cold.status_code == 200
    assert r_cold.json()["model_type"] == "gnn"

    r_combo = client.post(
        "/api/predict/combination",
        json={"drug_a": d0["drug_id"], "drug_b": d1["drug_id"], "model_type": "gnn", "top_n": 10},
    )
    assert r_combo.status_code == 200
    top_adr = r_combo.json()["predictions"][0]["adr"]

    r_exp = client.post(
        "/api/explain/combination",
        json={
            "drug_a": d0["drug_id"],
            "drug_b": d1["drug_id"],
            "target_adr": top_adr,
            "model_type": "gnn",
            "top_k": 5,
        },
    )
    assert r_exp.status_code == 200
    exp = r_exp.json()["explanation"]
    assert exp["method"] == "gnn_gradient_x_input"
    assert len(exp["drug_a_top_atoms"]) == 5
    assert len(exp["drug_b_top_atoms"]) == 5
