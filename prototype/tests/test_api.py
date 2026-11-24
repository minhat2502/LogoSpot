"""Kiểm thử hợp đồng API với MÔ HÌNH GIẢ (không chứng minh độ chính xác hay tốc độ).

Chạy: python -m pytest -q tests
"""
import io, os, sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ["LOGOSPOT_SKIP_LOAD"] = "1"
os.environ["LOGOSPOT_DEVICE"] = "cpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as A  # noqa: E402
import logospot_core as core  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

NAMES = {i: f"brand{i}" for i in range(52)}


class FakeModel:
    names = NAMES


def fake_run(model, img, mode, device):
    """Hộp cố định theo tỉ lệ ảnh: góc trên-trái 10%-30%; một hộp score thấp."""
    H, W = img.shape[:2]
    P = np.array([[0.1 * W, 0.1 * H, 0.3 * W, 0.3 * H, 0.9, 3],
                  [0.5 * W, 0.5 * H, 0.6 * W, 0.6 * H, 0.2, 7]])
    return P, (core.n_tiles(W, H) if mode == "sahi" else 0)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(core, "run", fake_run)
    A.load_model(loader=lambda: (FakeModel(), {"sha256": "fake", "device": "cpu"}))
    assert A.S.model is not None, A.S.error
    return TestClient(A.app)


def img_bytes(w, h, fmt="PNG", exif_orient=None, color=(200, 30, 30)):
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    if exif_orient:
        ex = Image.Exif(); ex[0x0112] = exif_orient
        im.save(buf, fmt, exif=ex.tobytes())
    else:
        im.save(buf, fmt)
    return buf.getvalue()


def post(c, data, name="a.png", mode="sahi", **kw):
    return c.post("/api/predict", files={"file": (name, data, "application/octet-stream")},
                  data={"mode": mode, **{k: str(v).lower() for k, v in kw.items()}})


def test_health_ready(client):
    r = client.get("/api/health"); j = r.json()
    assert r.status_code == 200 and j["ok"] and j["n_classes"] == 52
    assert j["limits"]["max_bytes"] == 10 * 1024 * 1024 and j["limits"]["max_side"] == 4096


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("mode", ["sahi", "single"])
def test_formats_and_threshold(client, fmt, mode):
    r = post(client, img_bytes(800, 600, fmt), mode=mode); j = r.json()
    assert r.status_code == 200 and j["ok"]
    assert j["threshold"] == core.THRESHOLDS[mode]
    assert [d["brand_name"] for d in j["detections"]] == ["brand3"]          # hộp 0,2 bị lọc
    assert j["image_size"] == {"width": 800, "height": 600}
    assert j["n_tiles"] == (core.n_tiles(800, 600) if mode == "sahi" else 0)
    assert set(j["processing_time_ms"]) >= {"decode", "inference", "pipeline", "server_total"}


@pytest.mark.parametrize("w,h,used", [(1000, 800, "sahi"), (1440, 600, "sahi"), (1441, 500, "single"), (500, 3000, "single")])
def test_auto_mode_switches_by_size(client, w, h, used):
    """Chế độ auto trên CPU (bộ kiểm thử đặt LOGOSPOT_DEVICE=cpu): SAHI-lọc khi cạnh dài <= 1.440 px, ngược lại một lượt.
    Trên GPU ngưỡng là 2.048 px (test_effective_mode_cpu_limit)."""
    r = post(client, img_bytes(w, h), mode="auto"); j = r.json()
    assert r.status_code == 200 and j["mode"] == "auto" and j["mode_used"] == used
    assert j["threshold"] == core.THRESHOLDS[used]
    assert j["n_tiles"] == (core.n_tiles(w, h) if used == "sahi" else 0)


def test_default_mode_is_auto(client):
    r = client.post("/api/predict", files={"file": ("a.png", img_bytes(800, 600), "application/octet-stream")})
    assert r.status_code == 200 and r.json()["mode"] == "auto"


def test_effective_mode_cpu_limit():
    assert core.effective_mode("auto", 1440, 900, "cpu") == "sahi"
    assert core.effective_mode("auto", 1441, 900, "cpu") == "single"
    assert core.effective_mode("auto", 1441, 900, 0) == "sahi"
    assert core.effective_mode("auto", 2048, 900, 0) == "sahi"
    assert core.effective_mode("auto", 2049, 900, 0) == "single"
    assert core.effective_mode("sahi", 4000, 3000, "cpu") == "sahi"


def test_raw_output_keeps_all(client):
    j = post(client, img_bytes(300, 200), raw_output=True).json()
    assert len(j["detections"]) == 2


def test_empty_file(client):
    r = post(client, b""); assert r.status_code == 400 and r.json()["error"]["code"] == "empty_file"


def test_corrupt_png(client):
    data = img_bytes(200, 200)[:60]
    r = post(client, data); assert r.status_code == 400 and r.json()["error"]["code"] == "corrupt_image"


def test_text_file(client):
    r = post(client, b"day khong phai anh", name="x.jpg")
    assert r.status_code in (400, 415) and not r.json()["ok"]


def test_gif_rejected(client):
    r = post(client, img_bytes(50, 50, "GIF"), name="x.gif")
    assert r.status_code == 415 and r.json()["error"]["code"] == "bad_format"


def test_wrong_extension_but_valid_content(client):
    r = post(client, img_bytes(120, 80, "PNG"), name="anh.jpg")      # tin nội dung, không tin đuôi tệp
    assert r.status_code == 200


def test_size_limit_boundary(client):
    base = img_bytes(64, 64, "PNG"); limit = 10 * 1024 * 1024
    ok = base + b"\0" * (limit - len(base))                           # đúng 10 MiB (dữ liệu thừa sau IEND)
    assert len(ok) == limit and post(client, ok).status_code == 200
    r = post(client, ok + b"\0"); assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"


def test_side_limit_boundary(client):
    assert post(client, img_bytes(4096, 16)).status_code == 200
    r = post(client, img_bytes(4097, 16)); assert r.status_code == 413 and r.json()["error"]["code"] == "image_too_large"
    r = post(client, img_bytes(16, 4097)); assert r.status_code == 413


def test_side_limit_after_exif(client):
    # 4097x16 lưu với EXIF xoay 90° -> sau chuẩn hóa là 16x4097: vẫn vượt
    r = post(client, img_bytes(4097, 16, "JPEG", exif_orient=6), name="a.jpg"); assert r.status_code == 413


def test_exif_rotation_coordinates(client):
    j = post(client, img_bytes(400, 200, "JPEG", exif_orient=6), name="r.jpg").json()
    assert j["image_size"] == {"width": 200, "height": 400} and j["exif_orientation"] == 6
    x1, y1, x2, y2 = j["detections"][0]["bbox_xyxy"]
    assert (x1, y1, x2, y2) == pytest.approx((20, 40, 60, 120))       # theo ảnh đã xoay
    shown = Image.open(io.BytesIO(__import__("base64").b64decode(j["image_jpeg_base64"])))
    assert shown.size == (200, 400)                                   # ảnh hiển thị khớp hệ tọa độ


def test_bad_mode(client):
    r = post(client, img_bytes(100, 100), mode="xyz"); assert r.status_code == 400


def test_no_file(client):
    r = client.post("/api/predict", data={"mode": "sahi"}); assert r.status_code == 400


def test_startup_missing_weights(monkeypatch):
    monkeypatch.setenv("LOGOSPOT_WEIGHTS", "khong_ton_tai.pt")
    A.load_model()
    c = TestClient(A.app)
    r = c.get("/api/health"); assert r.status_code == 503 and "checkpoint" in r.json()["error"]
    r = post(c, img_bytes(100, 100)); assert r.status_code == 503


def test_startup_wrong_class_count(monkeypatch):
    class M:
        names = {i: str(i) for i in range(47)}
    A.load_model(loader=lambda: (M(), {}))
    r = TestClient(A.app).get("/api/health"); assert r.status_code == 503 and "52" in r.json()["error"]
