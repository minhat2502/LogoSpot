"""Kiểm thử bộ gom số liệu trình diễn (monitor.py)."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor import Monitor  # noqa: E402


def ok(ms, brands, **kw):
    return {"ok": True, "error_code": None, "mode": "auto", "mode_used": "sahi", "n_det": len(brands),
            "brands": brands, "pipeline_ms": ms, "inference_ms": ms * 0.8, **kw}


def test_snapshot_empty():
    s = Monitor(None).snapshot()
    assert s["n_requests"] == 0 and s["n_errors"] == 0 and s["n_logos"] == 0
    assert s["latency_ms"]["median"] is None and s["latency_ms"]["n"] == 0
    assert s["labeled"]["precision"] is None and s["labeled"]["recall"] is None
    assert s["recent"] == [] and s["brands"] == []


def test_record_aggregates():
    m = Monitor(None)
    m.record(ok(100, ["a", "b"])); m.record(ok(200, ["a"])); m.record(ok(300, []))
    m.record({"ok": False, "error_code": "corrupt_image"})
    s = m.snapshot()
    assert s["n_requests"] == 4 and s["n_ok"] == 3 and s["n_errors"] == 1
    assert s["errors"] == {"corrupt_image": 1}
    assert s["n_logos"] == 3 and s["brands"][0] == ["a", 2]
    assert s["latency_ms"]["median"] == 200 and s["latency_ms"]["max"] == 300 and s["latency_ms"]["n"] == 3
    assert s["modes_used"] == {"sahi": 3}
    assert len(s["recent"]) == 3 and s["recent"][-1]["ms"] == 300


def test_labeled_pr():
    m = Monitor(None)
    m.record(ok(100, ["a"], sample_id="s1", tp=3, fp=1, fn=1))
    m.record(ok(100, ["a"], sample_id="s2", tp=1, fp=0, fn=2))
    m.record(ok(100, ["a"]))                       # ảnh tải lên: không tính vào P/R
    lab = m.snapshot()["labeled"]
    assert lab["n_images"] == 2 and (lab["tp"], lab["fp"], lab["fn"]) == (4, 1, 3)
    assert abs(lab["precision"] - 4 / 5) < 1e-9 and abs(lab["recall"] - 4 / 7) < 1e-9


def test_recent_capped():
    m = Monitor(None)
    for i in range(70):
        m.record(ok(i, []))
    assert len(m.snapshot()["recent"]) == 60


def test_jsonl_and_reset(tmp_path):
    m = Monitor(tmp_path)
    m.record(ok(100, ["a"])); m.record({"ok": False, "error_code": "bad_format"})
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1 and len(files[0].stem) == 8
    lines = files[0].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["error_code"] == "bad_format"
    m.reset()
    assert m.snapshot()["n_requests"] == 0
