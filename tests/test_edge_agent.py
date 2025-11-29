from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

import edge.agent as agent


def test_pair_device_updates_config(tmp_path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "gateway_url": "http://localhost:8000",
        "pair_code": "ABC123",
        "last_pair_code": None,
        "device_token": None,
        "device_id": None,
        "capture_interval_s": 10,
        "camera_index": 0,
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data))
    cfg = agent.Config.load(cfg_path)

    def fake_post(url, json, timeout):
        assert url == "http://localhost:8000/api/devices/pair"
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"device_id": "dev-1", "device_token": "tok-1"},
            text="ok",
        )

    monkeypatch.setattr(agent.requests, "post", fake_post)
    paired = agent.pair_device(cfg, cfg_path)

    saved = yaml.safe_load(cfg_path.read_text())
    assert saved["pair_code"] == "ABC123"
    assert saved["last_pair_code"] == "ABC123"
    assert paired.device_id == "dev-1"
    assert paired.device_token == "tok-1"


def test_run_inference_returns_mean() -> None:
    frame = np.array([[0, 0], [2, 2]], dtype=np.uint8)
    value = agent.run_inference(frame)
    assert value == 1.0
