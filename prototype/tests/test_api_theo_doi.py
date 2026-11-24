"""Kiểm thử API ảnh mẫu và số liệu theo dõi với MÔ HÌNH GIẢ."""
import io, json, os, sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ["LOGOSPOT_SKIP_LOAD"] = "1"
os.environ["LOGOSPOT_DEVICE"] = "cpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as A  # noqa: E402
import logospot_core as core  # noqa: E402
from monitor import Monitor  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

NAMES = {i: f"brand{i}" for i in range(52)}


class FakeModel:
    names = NAMES


def fake_run(model, img, mode, device):
    """Một hộp brand3 điểm 0,9 ở góc 10%-30%; một hộp điểm thấp bị lọc."""
    H, W = img.shape[:2]
    return np.array([[0.1 * W, 0.1 * H, 0.3 * W, 0.3 * H, 0.9, 3],
                     [0.5 * W, 0.5 * H, 0.6 * W, 0.6 * H, 0.2, 7]]), 0


def png(w, h):
    buf = io.BytesIO(); Image.new("RGB", (w, h), (90, 90, 200)).save(buf, "PNG"); return buf.getvalue()


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "run", fake_run)
    (tmp_path / "a.png").write_bytes(png(400, 300))
    (tmp_path / "b.png").write_bytes(png(200, 200))
    meta = {"samples": [
        # s1: nhãn trùng hộp dự đoán (brand3) + một logo brand9 mà mô hình giả bỏ sót
        {"id": "s1", "file": "a.png", "group": "vn", "width": 400, "height": 300,
         "gt": [{"brand_name": "brand3", "bbox_xyxy": [40, 30, 120, 90]},
                {"brand_name": "brand9", "bbox_xyxy": [300, 200, 380, 280]}]},
        {"id": "s2", "file": "b.png", "group": "qt", "width": 200, "height": 200, "gt": []}]}
    (tmp_path / "anh_mau_demo.json").write_text(json.dumps(meta), encoding="utf-8")
    A.set_samples(tmp_path / "anh_mau_demo.json")
    A.S.monitor = Monitor(None)
    A.load_model(loader=lambda: (FakeModel(), {"sha256": "fake", "device": "cpu"}))
    return TestClient(A.app)


def run_sample(c, sid, mode="sahi"):
    return c.post("/api/predict", data={"sample_id": sid, "mode": mode})


def test_samples_list(client):
    j = client.get("/api/samples").json()
    assert j["ok"] and [s["id"] for s in j["samples"]] == ["s1", "s2"]
    assert j["samples"][0]["n_gt"] == 2 and j["samples"][0]["group"] == "vn" and "gt" not in j["samples"][0]


def test_predict_sample_evaluation(client):
    j = run_sample(client, "s1").json()
    assert j["ok"] and j["sample"]["id"] == "s1" and len(j["ground_truth"]) == 2
    ev = j["evaluation"]
    assert (ev["tp"], ev["fp"], ev["fn"]) == (1, 0, 1) and ev["missed"] == [1]
    lab = client.get("/api/metrics").json()["labeled"]
    assert lab["n_images"] == 1 and lab["tp"] == 1 and lab["fn"] == 1


def test_sample_without_labels(client):
    ev = run_sample(client, "s2").json()["evaluation"]
    assert ev["fp"] == 1 and ev["recall"] is None


def test_file_wins_over_sample(client):
    r = client.post("/api/predict", files={"file": ("x.png", png(100, 100), "image/png")},
                    data={"sample_id": "s1", "mode": "sahi"})
    j = r.json()
    assert j["ok"] and "evaluation" not in j and j["image_size"] == {"width": 100, "height": 100}


def test_unknown_sample_404(client):
    r = run_sample(client, "khong_co")
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_sample"
    m = client.get("/api/metrics").json()
    assert m["n_errors"] == 1 and m["errors"] == {"unknown_sample": 1}


def test_metrics_counts_and_reset(client):
    client.post("/api/predict", files={"file": ("x.png", png(100, 100), "image/png")}, data={"mode": "auto"})
    run_sample(client, "s1")
    client.post("/api/predict", files={"file": ("x.png", b"\x89PNG\r\n\x1a\nhong", "image/png")}, data={"mode": "auto"})
    m = client.get("/api/metrics").json()
    assert m["n_requests"] == 3 and m["n_ok"] == 2 and m["n_errors"] == 1 and m["errors"] == {"corrupt_image": 1}
    assert m["n_logos"] == 2 and m["brands"] == [["brand3", 2]] and m["latency_ms"]["n"] == 2
    assert m["device"] == "cpu" and m["vram_mb"] is None
    assert client.post("/api/metrics/reset").json()["ok"]
    assert client.get("/api/metrics").json()["n_requests"] == 0


def test_raw_output_not_tracked(client):
    client.post("/api/predict", files={"file": ("x.png", png(100, 100), "image/png")},
                data={"mode": "sahi", "raw_output": "true"})
    assert client.get("/api/metrics").json()["n_requests"] == 0


def test_metrics_empty(client):
    r = client.get("/api/metrics"); m = r.json()
    assert r.status_code == 200 and m["ok"] and m["latency_ms"]["median"] is None and m["labeled"]["precision"] is None


def test_health_reference_ap(client):
    ref = client.get("/api/health").json()["reference_ap"]
    assert ref["single"] == 0.734 and ref["sahi"] == 0.751 and ref["auto"] == 0.739   # CPU: ngưỡng 1.440 px


def test_monitor_page(client):
    r = client.get("/monitor")
    assert r.status_code == 200 and "Theo dõi" in r.text


def test_no_samples_file(client, tmp_path):
    A.set_samples(tmp_path / "khong_co.json")
    assert client.get("/api/samples").json()["samples"] == []
