from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_upload_and_train_classification():
    rows = ["f1,f2,cat,target"]
    for i in range(40):
        label = 1 if i % 2 == 0 else 0
        rows.append(f"{i * 1.1},{i * 0.5 + label * 5},{'A' if label else 'B'},{label}")
    csv_bytes = "\n".join(rows).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("sample.csv", csv_bytes, "text/csv")})
    assert up.status_code == 200
    ds_id = up.json()["dataset_id"]

    tr = client.post(
        "/api/experiments/train",
        json={"dataset_id": ds_id, "target_column": "target", "task_type": "classification"},
    )
    assert tr.status_code == 200
    assert len(tr.json()["results"]) >= 6
