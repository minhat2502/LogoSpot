"""LogoSpot prototype: FastAPI + một trang HTML.

Chạy:  python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
Cấu hình qua biến môi trường:
  LOGOSPOT_WEIGHTS  đường dẫn checkpoint E7 seed 2026 (bắt buộc)
  LOGOSPOT_SHA256   (tùy chọn) mã băm mong đợi; sai thì không nạp
  LOGOSPOT_DEVICE   "0" (GPU, mặc định) hoặc "cpu" (phải ghi rõ); không tự chuyển CPU khi thiếu GPU
  LOGOSPOT_THREADS  số thread CPU khi LOGOSPOT_DEVICE=cpu (mặc định 2)
  LOGOSPOT_SAMPLES  (tùy chọn) danh sách ảnh mẫu có nhãn; mặc định anh_mau_demo/anh_mau_demo.json

Trang: /  (nhận diện), /monitor (theo dõi buổi trình diễn), /docs (tài liệu API, FastAPI tự sinh).
"""
import base64, hashlib, io, json, os, threading, time
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

import logospot_core as core
from anh_mau import load_samples, match
from monitor import Monitor

MAX_BYTES = 10 * 1024 * 1024          # 10 MiB
MAX_SIDE = 4096                        # cạnh dài sau chuẩn hóa EXIF
FORMATS = {"JPEG", "PNG", "WEBP"}
HERE = Path(__file__).parent
LOG_DIR = HERE / "ket_qua" / "nhat_ky_demo"
# AP (mAP@0.5:0.95) đã đo trên test v6.1, trung bình hai seed (Mục 3.7.4, 3.8). Chỉ để tham chiếu:
# một ảnh tải lên không có nhãn nên không tính được độ chính xác riêng cho ảnh đó.
REFERENCE_AP = {"tap": "test v6.1, trung bình 2 seed", "single": 0.734, "sahi": 0.751,
                "auto": {"gpu": 0.743, "cpu": 0.739}}

Image.MAX_IMAGE_PIXELS = 64_000_000   # chặn ảnh "bom giải nén" trước khi kiểm tra cạnh


class State:
    model = None
    names = None
    error = None
    info = {}
    lock = threading.Lock()
    monitor = Monitor(None)              # lifespan thay bằng bản có ghi nhật ký khi chạy máy chủ thật
    samples = {}


S = State()


def set_samples(path):
    S.samples = load_samples(path)


set_samples(os.environ.get("LOGOSPOT_SAMPLES") or HERE / "anh_mau_demo" / "anh_mau_demo.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_model(loader=None):
    """Nạp mô hình một lần. loader dùng cho kiểm thử (mô hình giả)."""
    S.model = S.names = S.error = None
    try:
        dev = os.environ.get("LOGOSPOT_DEVICE", "0").strip().lower()
        if loader is not None:
            S.model, S.info = loader()
        else:
            w = os.environ.get("LOGOSPOT_WEIGHTS", "")
            if not w or not Path(w).is_file():
                raise RuntimeError(f"Không tìm thấy checkpoint: LOGOSPOT_WEIGHTS='{w}'")
            digest = sha256(w)
            want = os.environ.get("LOGOSPOT_SHA256", "").strip().lower()
            if want and want != digest:
                raise RuntimeError(f"SHA-256 checkpoint không khớp: {digest} != {want}")
            import torch, ultralytics
            from ultralytics import YOLO
            if dev == "cpu":
                torch.set_num_threads(int(os.environ.get("LOGOSPOT_THREADS", "2")))
            elif not torch.cuda.is_available():
                raise RuntimeError("Không có GPU CUDA. Cài torch bản CUDA, hoặc đặt LOGOSPOT_DEVICE=cpu nếu muốn chạy CPU.")
            t0 = time.perf_counter()
            S.model = YOLO(w)
            S.info = {"weights": str(Path(w).name), "sha256": digest, "ultralytics": ultralytics.__version__,
                      "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                      "device": "cpu" if dev == "cpu" else torch.cuda.get_device_name(int(dev)),
                      "threads": torch.get_num_threads() if dev == "cpu" else None}
            # khởi động: một lượt để nạp kernel, đo riêng
            import numpy as np
            core.pred(S.model, np.zeros((640, 640, 3), np.uint8), _device())
            S.info["load_s"] = round(time.perf_counter() - t0, 2)
        S.names = [S.model.names[i] for i in range(len(S.model.names))]
        if len(S.names) != 52:
            raise RuntimeError(f"Checkpoint có {len(S.names)} lớp, cần 52")
        S.info.update({"n_classes": len(S.names), "thresholds": core.THRESHOLDS, "imgsz": core.IMGSZ,
                       "auto_max_side": core.AUTO_MAX_SIDE["cpu" if str(_device()) == "cpu" else "gpu"],
                       "limits": {"max_bytes": MAX_BYTES, "max_side": MAX_SIDE, "formats": sorted(FORMATS)}})
    except Exception as e:  # noqa: BLE001 - báo lỗi cấu hình qua /api/health
        S.model, S.error = None, str(e)


def _device():
    d = os.environ.get("LOGOSPOT_DEVICE", "0").strip().lower()
    return "cpu" if d == "cpu" else int(d)


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("LOGOSPOT_SKIP_LOAD") != "1":
        S.monitor = Monitor(LOG_DIR)
        load_model()
    yield


app = FastAPI(title="LogoSpot", lifespan=lifespan)


def _err(code, status, msg):
    return JSONResponse({"ok": False, "error": {"code": code, "message": msg}}, status_code=status)


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/health")
def health():
    if S.model is None:
        return JSONResponse({"ok": False, "status": "error", "error": S.error or "Mô hình chưa nạp"}, status_code=503)
    ref = {**REFERENCE_AP, "auto": REFERENCE_AP["auto"]["cpu" if str(_device()) == "cpu" else "gpu"]}
    return {"ok": True, "status": "ready", **S.info, "reference_ap": ref, "n_samples": len(S.samples)}


@app.get("/monitor")
def monitor_page():
    return FileResponse(HERE / "static" / "monitor.html")


@app.get("/api/samples")
def samples():
    """Ảnh mẫu có nhãn (test v6.1, rút ngẫu nhiên seed 2026) để chấm đúng/sai ngay khi trình diễn."""
    return {"ok": True, "samples": [{k: s[k] for k in ("id", "file", "group", "width", "height")} | {"n_gt": len(s["gt"])}
                                    for s in S.samples.values()]}


@app.get("/api/metrics")
def metrics():
    vram = None
    if S.model is not None and _device() != "cpu":
        import torch
        vram = round(torch.cuda.memory_reserved(_device()) / 2**20, 1)
    return {"ok": True, **S.monitor.snapshot(), "device": S.info.get("device"), "vram_mb": vram}


@app.post("/api/metrics/reset")
def metrics_reset():
    S.monitor.reset()
    return {"ok": True}


@app.post("/api/predict")
async def predict(file: UploadFile = File(None), mode: str = Form("auto"), return_image: bool = Form(True),
                  raw_output: bool = Form(False), sample_id: str = Form(None)):
    """Gửi `file` (ảnh tải lên) hoặc `sample_id` (ảnh mẫu có nhãn, xem /api/samples; kết quả có thêm
    ground_truth và evaluation). Có cả hai thì dùng `file`.
    raw_output=true: trả cả 100 hộp trước lọc ngưỡng hiển thị (dùng cho kiểm thử tích hợp, không ghi vào số liệu)."""
    t_recv = time.perf_counter()

    def err(code, status, msg):          # lỗi cũng được đếm trên trang Theo dõi
        if not raw_output:
            S.monitor.record({"ok": False, "error_code": code, "mode": mode, "sample_id": sample_id})
        return _err(code, status, msg)

    sample = None
    if file is None and sample_id:
        sample = S.samples.get(sample_id)
        if sample is None:
            return err("unknown_sample", 404, f"Không có ảnh mẫu '{sample_id}'")
    if S.model is None:
        return err("model_unavailable", 503, S.error or "Mô hình chưa nạp")
    if mode not in core.MODES:
        return err("bad_mode", 400, "mode phải là 'auto', 'sahi' hoặc 'single'")
    if file is None and sample is None:
        return err("no_file", 400, "Chưa chọn tệp ảnh")
    raw = sample["path"].read_bytes() if sample is not None else await file.read(MAX_BYTES + 1)
    if len(raw) == 0:
        return err("empty_file", 400, "Tệp rỗng")
    if len(raw) > MAX_BYTES:
        return err("file_too_large", 413, "Tệp vượt 10 MiB")
    t0 = time.perf_counter()
    try:
        probe = core.open_image(io.BytesIO(raw))
        fmt = probe.format
        if fmt not in FORMATS:
            return err("bad_format", 415, f"Định dạng {fmt or 'không rõ'} không được hỗ trợ (JPEG, PNG, WebP)")
        w0, h0 = probe.size
        orient = (probe.getexif() or {}).get(0x0112, 1)
        W, H = (h0, w0) if orient in (5, 6, 7, 8) else (w0, h0)
        if max(W, H) > MAX_SIDE:
            return err("image_too_large", 413, f"Ảnh {W}x{H} px vượt cạnh dài {MAX_SIDE} px")
        img, pil = core.decode(raw)       # giải mã đầy đủ + chuẩn hóa EXIF
    except Exception as e:  # noqa: BLE001 - mọi lỗi giải mã (kể cả từ bản vá Image.open của ultralytics)
        return err("corrupt_image", 400, f"Tệp hỏng hoặc không phải ảnh ({type(e).__name__})")
    t_dec = time.perf_counter()
    used = core.effective_mode(mode, img.shape[1], img.shape[0], _device())
    with S.lock:                          # một luồng suy luận tại một thời điểm
        P, nt = core.run(S.model, img, used, _device())
        if _device() != "cpu":
            import torch
            torch.cuda.synchronize()
    t_inf = time.perf_counter()
    thr = None if raw_output else core.THRESHOLDS[used]
    dets = core.to_detections(P, S.names, thr)
    body = {"ok": True, "model_version": f"YOLO26s-E7-v6.1-seed2026 ({S.info.get('sha256', '')[:12]})",
            "mode": mode, "mode_used": used, "threshold": thr, "image_size": {"width": img.shape[1], "height": img.shape[0]},
            "exif_orientation": orient, "n_tiles": nt, "n_passes": nt + 1, "detections": dets}
    if sample is not None:
        body["sample"] = {"id": sample["id"], "file": sample["file"], "group": sample["group"]}
        body["ground_truth"] = sample["gt"]
        body["evaluation"] = match(dets, sample["gt"])
    t_json = time.perf_counter()
    body["processing_time_ms"] = {
        "decode": round((t_dec - t0) * 1e3, 1), "inference": round((t_inf - t_dec) * 1e3, 1),
        "pipeline": round((t_json - t0) * 1e3, 1),              # giải mã -> JSON (so được với notebook)
        "server_total": round((t_json - t_recv) * 1e3, 1)}      # kể cả đọc tệp từ request
    if return_image:
        buf = io.BytesIO(); pil.save(buf, "JPEG", quality=90)
        body["image_jpeg_base64"] = base64.b64encode(buf.getvalue()).decode()
    if not raw_output:
        ev = body.get("evaluation") or {}
        S.monitor.record({"ok": True, "mode": mode, "mode_used": used, "n_det": len(dets),
                          "brands": [d["brand_name"] for d in dets], "image_size": body["image_size"],
                          "pipeline_ms": body["processing_time_ms"]["pipeline"],
                          "inference_ms": body["processing_time_ms"]["inference"],
                          "sample_id": sample["id"] if sample else None,
                          "tp": ev.get("tp"), "fp": ev.get("fp"), "fn": ev.get("fn")})
    return body
