"""Đo độ trễ prototype LogoSpot (Bảng 3.15, nhóm "Hiệu năng" của Bảng 3.16).

Ví dụ (PowerShell):
  python bench.py --weights ..\\training\\...\\e7_seed2026_best.pt --images D:\\...\\images\\val --device 0
  python bench.py ... --device cpu --threads 4 --n 50 --warmup 10      # đo phụ trên CPU
  python bench.py ... --http http://127.0.0.1:8000                       # đo qua HTTP (server đang chạy)

Mỗi ảnh đo hai mức (Mục 2.8.4): "model" = suy luận + gộp trên ảnh đã giải mã;
"pipeline" = giải mã tệp + chuẩn hóa EXIF + suy luận + gộp + tạo JSON. Đồng bộ CUDA trước và sau vùng đo.
Chọn ảnh cố định (sắp xếp tên rồi xáo với seed 0), khởi động trước khi đo, ghi từng mẫu ra CSV.
Báo theo chế độ và nhóm cạnh dài: <= 2048 px, > 2048 đến <= 4096 px.
"""
import argparse, csv, hashlib, json, os, platform, random, statistics, sys, time
from pathlib import Path

import logospot_core as core

EXTS = (".jpg", ".jpeg", ".png", ".webp")
TARGET_MS = {"0": 1000.0, "cpu": 3000.0}


def stats(xs, target):
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {"n": len(s), "median_ms": round(statistics.median(s), 1), "p95_ms": round(p95, 1),
            "max_ms": round(s[-1], 1), "mean_ms": round(statistics.fmean(s), 1),
            "n_over_target": sum(x > target for x in s), "pass_rate": round(sum(x <= target for x in s) / len(s), 4)}


def env_info(device, threads, weights):
    import torch, ultralytics
    info = {"python": sys.version.split()[0], "os": platform.platform(), "cpu": platform.processor(),
            "torch": torch.__version__, "cuda_runtime_torch": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "ultralytics": ultralytics.__version__, "device": device, "precision": "FP32", "batch": 1}
    try:
        import sahi; info["sahi"] = sahi.__version__
    except Exception:
        pass
    if device != "cpu":
        p = torch.cuda.get_device_properties(int(device))
        info.update({"gpu": p.name, "gpu_mem_gb": round(p.total_memory / 2**30, 2)})
        try:
            import subprocess
            info["nvidia_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                   capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            info["nvidia_driver"] = None
    else:
        info["threads"] = torch.get_num_threads()
    try:
        import psutil; info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    h = hashlib.sha256(open(weights, "rb").read()).hexdigest() if weights else None
    info["weights_sha256"] = h
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--images", required=True, help="thư mục ảnh (mặc định ảnh validation)")
    ap.add_argument("--device", default="0", help="'0' (GPU) hoặc 'cpu'")
    ap.add_argument("--threads", type=int, default=2, help="số thread khi --device cpu")
    ap.add_argument("--modes", default="single,sahi,auto")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--http", default=None, help="đo qua HTTP tới server đang chạy, vd http://127.0.0.1:8000")
    ap.add_argument("--label", default="", help="nhãn ghi kèm, vd 'smoke' khi chạy ít ảnh")
    ap.add_argument("--out", default="ket_qua/do_tre")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in EXTS)
    random.Random(0).shuffle(files); files = files[:a.n]
    assert files, "Không thấy ảnh"
    label = a.label or ("smoke" if a.n < 200 else "")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{'http' if a.http else ('gpu' if a.device != 'cpu' else 'cpu')}{'_' + label if label else ''}"
    target = TARGET_MS["cpu" if a.device == "cpu" else "0"]
    raws = [f.read_bytes() for f in files]
    rows, summary = [], {"label": label, "n_images": len(files), "warmup": a.warmup, "target_ms": target,
                         "image_list": [f.name for f in files]}

    if a.http:
        import requests
        summary["env"] = {"http": a.http, "health": requests.get(a.http + "/api/health", timeout=30).json()}
        for mode in a.modes.split(","):
            for k in range(a.warmup):
                requests.post(a.http + "/api/predict", files={"file": ("w", raws[k % len(raws)])},
                              data={"mode": mode, "return_image": "true"}, timeout=600)
            for f, raw in zip(files, raws):
                t0 = time.perf_counter()
                r = requests.post(a.http + "/api/predict", files={"file": (f.name, raw)},
                                  data={"mode": mode, "return_image": "true"}, timeout=600).json()
                t = (time.perf_counter() - t0) * 1e3
                rows.append({"mode": mode, "mode_used": r.get("mode_used", mode), "file": f.name, "width": r["image_size"]["width"],
                             "height": r["image_size"]["height"], "n_tiles": r["n_tiles"], "n_passes": r["n_passes"],
                             "server_pipeline_ms": r["processing_time_ms"]["pipeline"], "http_ms": round(t, 2)})
            print(mode, "xong", flush=True)
        key_a, key_b = "server_pipeline_ms", "http_ms"
    else:
        import torch
        from ultralytics import YOLO
        if a.device == "cpu":
            torch.set_num_threads(a.threads)
            dev = "cpu"
        else:
            assert torch.cuda.is_available(), "Không có CUDA: cài torch bản CUDA hoặc dùng --device cpu"
            dev = int(a.device)
        sync = (lambda: torch.cuda.synchronize()) if dev != "cpu" else (lambda: None)
        t0 = time.perf_counter(); model = YOLO(a.weights); names = [model.names[i] for i in range(len(model.names))]
        load_s = time.perf_counter() - t0
        summary["env"] = env_info(a.device, a.threads, a.weights); summary["load_checkpoint_s"] = round(load_s, 2)
        imgs = [core.decode(r)[0] for r in raws]
        summary["warmup_s"] = {}
        for mode in a.modes.split(","):
            t0 = time.perf_counter()
            for k in range(a.warmup):
                core.run(model, imgs[k % len(imgs)], mode, dev)
            sync(); summary["warmup_s"][mode] = round(time.perf_counter() - t0, 2)
            if dev != "cpu":
                torch.cuda.reset_peak_memory_stats()
            for f, raw, img in zip(files, raws, imgs):
                sync(); t0 = time.perf_counter()
                P, nt = core.run(model, img, mode, dev)
                sync(); t_model = (time.perf_counter() - t0) * 1e3
                sync(); t0 = time.perf_counter()
                im2, _ = core.decode(raw); P2, _ = core.run(model, im2, mode, dev)
                used = core.effective_mode(mode, img.shape[1], img.shape[0], dev)
                _ = json.dumps(core.to_detections(P2, names, core.THRESHOLDS[used]))
                sync(); t_pipe = (time.perf_counter() - t0) * 1e3
                rows.append({"mode": mode, "mode_used": used, "file": f.name, "width": img.shape[1], "height": img.shape[0],
                             "n_tiles": nt, "n_passes": nt + 1, "model_ms": round(t_model, 2),
                             "pipeline_ms": round(t_pipe, 2)})
            if dev != "cpu":
                summary.setdefault("vram_peak_mb", {})[mode] = {
                    "allocated": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "reserved": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
            print(mode, "xong", flush=True)
        key_a, key_b = "model_ms", "pipeline_ms"

    groups = {"tat_ca": lambda r: True, "canh_dai<=2048": lambda r: max(r["width"], r["height"]) <= 2048,
              "2048<canh_dai<=4096": lambda r: 2048 < max(r["width"], r["height"]) <= 4096}
    summary["results"] = {}
    for mode in a.modes.split(","):
        R = [r for r in rows if r["mode"] == mode]
        summary["results"][mode] = {
            g: {key_a: stats([r[key_a] for r in R if f(r)], target), key_b: stats([r[key_b] for r in R if f(r)], target),
                "tiles_median": statistics.median([r["n_tiles"] for r in R if f(r)]) if any(f(r) for r in R) else None}
            for g, f in groups.items()}
    summary["note"] = ("n=0 nghĩa là không có ảnh trong nhóm; không suy diễn. Mục tiêu so với "
                       f"'{key_b}' (toàn luồng). Thời gian nạp checkpoint và khởi động ghi riêng.")
    json.dump(summary, open(out / f"do_tre_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out / f"do_tre_{tag}_tung_anh.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary["results"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
