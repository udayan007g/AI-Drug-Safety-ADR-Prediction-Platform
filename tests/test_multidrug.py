"""End-to-end tests for multi-drug network analysis, SQLite evidence lookup, and case studies."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_includes_evidence_db():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["evidence_db_ready"] is True
    assert body["catalog_drugs"] >= 817


def test_case_studies_cover_all_five_categories():
    r = client.get("/api/case-studies")
    assert r.status_code == 200
    body = r.json()
    cats = set(body["categories"])
    for expected in ["Cough and Cold", "Fever", "Headache", "Pain and Inflammation", "Common Infections"]:
        assert expected in cats
    for cs in body["case_studies"]:
        assert cs["molecular_mechanism"]["covalent_bond_formed"] is False
        assert len(cs["references"]) >= 1
        assert cs["knowledge_gaps"]


def test_triple_whammy_multidrug_regimen_and_patient_context():
    r = client.post(
        "/api/analyze/regimen",
        json={
            "drugs": ["Ibuprofen", "Lisinopril", "Furosemide"],
            "patient_context": {
                "age": 74,
                "renal_function": "impaired",
                "conditions": ["hypertension"],
            },
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["drug_count"] == 3
    assert data["pair_count"] == 3
    assert len(data["network"]["nodes"]) == 3
    assert len(data["network"]["edges"]) == 3
    assert data["highest_severity_pair"]["color"] == "red"
    assert data["highest_severity_pair"]["emergency_warning"]

    patterns = data["multi_drug_analysis"]["compounding_patterns"]
    assert any("Triple Whammy" in p["name"] for p in patterns)
    assert len(data["patient_context_advisories"]) >= 2

    edge0 = data["network"]["edges"][0]
    assert edge0["molecular_mechanism"]["covalent_bond_formed"] is False
    assert "combination_associated" in edge0["symptom_breakdown"]
    assert len(edge0["ml_predictions"]["random_forest_top"]) > 0
    assert len(edge0["ml_predictions"]["gnn_top"]) > 0


def test_regimen_rejects_fewer_than_two_distinct_drugs():
    r = client.post("/api/analyze/regimen", json={"drugs": ["Aspirin", "Aspirin"]})
    assert r.status_code == 400


def test_conflicting_evidence_headache_case():
    r = client.post("/api/analyze/regimen", json={"drugs": ["Sumatriptan", "Sertraline"]})
    assert r.status_code == 200
    edge = r.json()["network"]["edges"][0]
    assert edge["color"] == "yellow"
    assert "Conflicting" in edge["evidence_status"] or "Limited" in edge["evidence_status"]
    assert any("18092054" in ref["source"] or "29482205" in ref["source"] for ref in edge["references"])
