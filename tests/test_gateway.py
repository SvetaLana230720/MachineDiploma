import gateway.main as gw
from fastapi.testclient import TestClient


def setup_function(_: object) -> None:
    # Fresh DB state for each test.
    gw.Base.metadata.drop_all(bind=gw.engine)
    gw.Base.metadata.create_all(bind=gw.engine)


def test_pair_and_reading_flow() -> None:
    client = TestClient(gw.app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Gateway API" in resp.text

    meta = client.get("/meta").json()
    assert meta["status"] == "ok"
    assert "create_pair_code" in meta["routes"]

    # Create pair code for user
    resp = client.post("/api/pair-codes", json={"telegram_id": "u1", "telegram_username": "alice", "code": "DEVTEST"})
    assert resp.status_code == 200
    pair_code = resp.json()["pair_code"]
    assert pair_code == "DEVTEST"

    # Status should be pending
    resp = client.get(f"/api/pair-codes/{pair_code}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "pending"

    # Pair device with code
    resp = client.post("/api/devices/pair", json={"pair_code": pair_code, "hw_uid": "hw-1"})
    assert resp.status_code == 200
    data = resp.json()
    device_id, token = data["device_id"], data["device_token"]

    # Status should be paired
    resp = client.get(f"/api/pair-codes/{pair_code}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "paired"
    token1 = token

    # Re-pair same code should keep device_id but rotate token
    resp = client.post("/api/devices/pair", json={"pair_code": pair_code})
    assert resp.status_code == 200
    data2 = resp.json()
    assert data2["device_id"] == device_id
    assert data2["device_token"] != token1
    token2 = data2["device_token"]

    # Reading with old token should fail
    resp = client.post(
        "/api/readings",
        json={"device_id": device_id, "value": 99.0},
        headers={"Authorization": f"Bearer {token1}"},
    )
    assert resp.status_code == 401

    # Reading with new token works
    headers = {"Authorization": f"Bearer {token2}"}
    resp = client.post("/api/readings", json={"device_id": device_id, "value": 55.5}, headers=headers)
    assert resp.status_code == 200

    # Send reading
    headers = {"Authorization": f"Bearer {token2}"}
    resp = client.post("/api/readings", json={"device_id": device_id, "value": 12.5}, headers=headers)
    assert resp.status_code == 200
    reading_id = resp.json()["reading_id"]
    assert reading_id

    # Fetch readings
    resp = client.get("/api/readings", params={"device_id": device_id})
    assert resp.status_code == 200
    readings = resp.json()["readings"]
    assert len(readings) == 2
    assert readings[-1]["value"] == 12.5

    # List devices for user
    resp = client.get("/api/devices", params={"telegram_id": "u1"})
    assert resp.status_code == 200
    devices = resp.json()["devices"]
    assert len(devices) == 1
    assert devices[0]["id"] == device_id


def test_invalid_token_rejected() -> None:
    client = TestClient(gw.app)
    resp = client.post(
        "/api/readings",
        json={"device_id": "d1", "value": 1.0},
        headers={"Authorization": "Bearer badtoken"},
    )
    assert resp.status_code == 401


def test_claim_existing_code_conflict() -> None:
    client = TestClient(gw.app)
    body = {"telegram_id": "u1", "telegram_username": "alice", "code": "BOX123"}
    resp = client.post("/api/pair-codes", json=body)
    assert resp.status_code == 200
    # Same user should be allowed (idempotent)
    resp = client.post("/api/pair-codes", json=body)
    assert resp.status_code == 200

    # Code can be consumed by device
    resp = client.post("/api/devices/pair", json={"pair_code": "BOX123"})
    assert resp.status_code == 200

    # Status for paired code
    resp = client.get("/api/pair-codes/BOX123")
    assert resp.status_code == 200
    assert resp.json()["status"] == "paired"

    # Same user can request same code again (should 200)
    resp = client.post("/api/pair-codes", json=body)
    assert resp.status_code == 200

    # Different user gets conflict
    body_other = {"telegram_id": "u2", "telegram_username": "bob", "code": "BOX123"}
    resp = client.post("/api/pair-codes", json=body_other)
    assert resp.status_code == 409


def test_pair_code_status_not_found() -> None:
    client = TestClient(gw.app)
    resp = client.get("/api/pair-codes/NOCODE")
    assert resp.status_code == 404


def test_pair_device_requires_existing_code() -> None:
    client = TestClient(gw.app)
    resp = client.post("/api/devices/pair", json={"pair_code": "UNKNOWN"})
    assert resp.status_code == 404


def test_list_readings_not_found() -> None:
    client = TestClient(gw.app)
    resp = client.get("/api/readings", params={"device_id": "unknown"})
    assert resp.status_code == 404
