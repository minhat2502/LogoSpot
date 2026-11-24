"""Gom số liệu của buổi trình diễn cho trang Theo dõi (/monitor).

Giữ trong bộ nhớ và ghi thêm mỗi request một dòng JSON vào <log_dir>/<YYYYMMDD>.jsonl (không lưu ảnh).
Độ chính xác chỉ tính trên ảnh mẫu có nhãn (sample_id); ảnh tải lên không có nhãn nên không có P/R.
"""
import json, threading, time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

RECENT = 60


def _pct(xs, q):
    """Phân vị theo nội suy tuyến tính (giống numpy.percentile mặc định)."""
    if not xs:
        return None
    s = sorted(xs); k = (len(s) - 1) * q / 100; f = int(k); c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


class Monitor:
    def __init__(self, log_dir=None):
        self.log_dir = Path(log_dir) if log_dir else None
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.started_at = datetime.now().isoformat(timespec="seconds")
            self.n_requests = self.n_ok = 0
            self.errors, self.brands, self.modes = Counter(), Counter(), Counter()
            self.latencies = []
            self.recent = deque(maxlen=RECENT)
            self.n_labeled = self.tp = self.fp = self.fn = 0

    def record(self, ev):
        ev = {"t": datetime.now().isoformat(timespec="milliseconds"), **ev}
        with self._lock:
            self.n_requests += 1
            if not ev.get("ok"):
                self.errors[ev.get("error_code") or "unknown"] += 1
            else:
                self.n_ok += 1
                self.brands.update(ev.get("brands") or [])
                self.modes[ev.get("mode_used")] += 1
                ms = ev.get("pipeline_ms")
                if ms is not None:
                    self.latencies.append(float(ms))
                    self.recent.append({"t": ev["t"], "ms": float(ms), "mode_used": ev.get("mode_used"),
                                        "n_det": ev.get("n_det", 0)})
                if ev.get("sample_id") is not None and ev.get("tp") is not None:
                    self.n_labeled += 1
                    self.tp += ev["tp"]; self.fp += ev["fp"]; self.fn += ev["fn"]
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_dir / f"{time.strftime('%Y%m%d')}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def snapshot(self):
        with self._lock:
            L = self.latencies
            return {
                "started_at": self.started_at, "n_requests": self.n_requests, "n_ok": self.n_ok,
                "n_errors": self.n_requests - self.n_ok, "errors": dict(self.errors),
                "n_logos": sum(self.brands.values()),
                "brands": [[b, n] for b, n in self.brands.most_common()],
                "modes_used": dict(self.modes),
                "latency_ms": {"median": _pct(L, 50), "p95": _pct(L, 95),
                               "max": round(max(L), 1) if L else None, "n": len(L)},
                "recent": list(self.recent),
                "labeled": {"n_images": self.n_labeled, "tp": self.tp, "fp": self.fp, "fn": self.fn,
                            "precision": self.tp / (self.tp + self.fp) if self.tp + self.fp else None,
                            "recall": self.tp / (self.tp + self.fn) if self.tp + self.fn else None},
            }
