"""Kiểm thử ghép hộp dự đoán với nhãn (anh_mau.match) và đọc danh sách ảnh mẫu."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anh_mau import match, load_samples  # noqa: E402


def d(name, conf, box):
    return {"brand_name": name, "confidence": conf, "bbox_xyxy": box}


def g(name, box):
    return {"brand_name": name, "bbox_xyxy": box}


def test_match_basic():
    gts = [g("A", [0, 0, 100, 100]), g("B", [200, 200, 260, 260])]
    dets = [d("A", 0.9, [0, 0, 100, 80]), d("A", 0.8, [500, 500, 600, 600]), d("C", 0.7, [200, 200, 260, 260])]
    r = match(dets, gts)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 1)
    assert r["missed"] == [1] and sorted(r["false"]) == [1, 2]
    assert r["pairs"][0][:2] == [0, 0] and abs(r["pairs"][0][2] - 0.8) < 1e-6
    assert abs(r["precision"] - 1 / 3) < 1e-9 and r["recall"] == 0.5


def test_match_class_must_agree():
    r = match([d("B", 0.9, [0, 0, 100, 100])], [g("A", [0, 0, 100, 100])])
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)


def test_match_iou_threshold_inclusive():
    # IoU đúng 0,5: hộp dự đoán 0..100 x 0..50 nằm trong nhãn 0..100 x 0..100
    r = match([d("A", 0.9, [0, 0, 100, 50])], [g("A", [0, 0, 100, 100])])
    assert r["tp"] == 1


def test_match_greedy_by_confidence():
    gts = [g("A", [0, 0, 100, 100])]
    dets = [d("A", 0.6, [0, 0, 100, 100]), d("A", 0.9, [0, 0, 100, 90])]   # chưa sắp theo điểm
    r = match(dets, gts)
    assert r["tp"] == 1 and r["fp"] == 1 and r["pairs"][0][0] == 1 and r["false"] == [0]


def test_match_empty():
    r = match([], [g("A", [0, 0, 10, 10])])
    assert r["precision"] is None and r["recall"] == 0 and r["fn"] == 1
    r = match([d("A", 0.9, [0, 0, 10, 10])], [])
    assert r["recall"] is None and r["precision"] == 0 and r["fp"] == 1


def test_load_samples_missing(tmp_path):
    assert load_samples(tmp_path / "khong_co.json") == {}


def test_load_samples_skips_missing_image(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    meta = {"samples": [{"id": "s1", "file": "a.jpg", "group": "vn", "width": 10, "height": 10, "gt": []},
                        {"id": "s2", "file": "b.jpg", "group": "qt", "width": 10, "height": 10, "gt": []}]}
    p = tmp_path / "anh_mau_demo.json"; p.write_text(json.dumps(meta), encoding="utf-8")
    S = load_samples(p)
    assert list(S) == ["s1"] and S["s1"]["path"] == tmp_path / "a.jpg"
