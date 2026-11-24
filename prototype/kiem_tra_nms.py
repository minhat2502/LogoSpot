"""Kiểm tra YOLO26s E7 chạy nhánh nào: mặc định (nms=None) hay không NMS (nms=False).

Chạy (PowerShell, trong thư mục prototype):
  $env:NVIDIA_TF32_OVERRIDE = "0"
  .venv\\Scripts\\python.exe kiem_tra_nms.py

Suy luận một lượt @1280 trên 580 ảnh validation v6.1 (giống SAHI/run_raw2.py: conf 0,001, iou 0,7,
max_det 300, giữ 100 hộp), chấm pycocotools với nhãn v6.1. Ghi kết quả vào ket_qua/kiem_tra_nms/.
"""
import json, statistics, time, io, contextlib
from pathlib import Path
import numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
HERE = Path(__file__).parent
W = HERE.parent / "training/logospot_v6/08_v6_1_E6_E7_test_SAHI/checkpoint_prototype/e7_seed2026_best.pt"
IMG = HERE.parent / "DATA_LOGOSPOT_52_20261102_v6_OFFLINE/images/val"
OUT = HERE / "ket_qua/kiem_tra_nms"
GT = OUT / "instances_val_v6_1.json"
g = json.load(open(GT, encoding="utf-8"))
imgs = [(im["id"], np.asarray(Image.open(IMG / im["file_name"]).convert("RGB"))[:, :, ::-1].copy()) for im in g["images"]]


def run(nms):
    m = YOLO(str(W))
    kw = dict(imgsz=1280, conf=0.001, iou=0.7, max_det=300, device=0, verbose=False)
    if nms is not None:
        kw["nms"] = nms
    for _ in range(10):
        m.predict(imgs[0][1], **kw)
    head = m.predictor.model.model.model[-1] if hasattr(m.predictor.model, "model") else None
    info = {"autobackend_end2end": bool(getattr(m.predictor.model, "end2end", False)),
            "head_end2end": bool(getattr(head, "end2end", False)) if head is not None else None}
    dets, ts = [], []
    for iid, img in imgs:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        r = m.predict(img, **kw)[0]
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        b = r.boxes
        P = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1)
        P = P[np.argsort(-P[:, 4], kind="stable")][:100]
        for x1, y1, x2, y2, s, c in P:
            dets.append({"image_id": iid, "category_id": int(c) + 1, "score": float(s),
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    info.update({"median_ms": round(statistics.median(ts), 1), "n_dets": len(dets)})
    return dets, info


def coco(dets, cats=None):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(GT)); E = COCOeval(gt, gt.loadRes(dets), "bbox")
        if cats: E.params.catIds = cats
        E.evaluate(); E.accumulate(); E.summarize()
    return {"AP": round(E.stats[0], 4), "AP50": round(E.stats[1], 4), "APs": round(E.stats[3], 4)}


res = {}
for name, nms in (("mac_dinh_nms_None", None), ("khong_NMS_nms_False", False)):
    dets, info = run(nms)
    json.dump(dets, open(OUT / f"det_val_{name}.json", "w"))
    info["all"] = coco(dets)
    info["QT"] = coco(dets, list(range(1, 33)))["AP"]
    info["VN"] = coco(dets, list(range(33, 53)))["AP"]
    res[name] = info
    print(name, json.dumps(info, ensure_ascii=False), flush=True)
json.dump(res, open(OUT / "ket_qua_kiem_tra_nms.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Đã ghi", OUT / "ket_qua_kiem_tra_nms.json")
