"""Kiểm thử tích hợp (Bảng 2.12, nhóm "Tích hợp"): backend SAHI-lọc so với luồng đã chấm AP.

Tham chiếu: det_val_SAHIloc_seed2026.json (run_raw2.py + merge.py, cấu hình S1280_nms_f64, conf 0,001).
Quy tắc cố định TRƯỚC khi chạy (không đổi sau khi xem sai khác):
  * Ghép một-một cùng nhãn: IoU >= 0,99 và |chênh score| <= 1e-3 (tham lam theo score giảm dần,
    chọn cặp IoU cao nhất). Ghép trên toàn bộ hộp của hai phía, nên một hộp >= ngưỡng ở phía này
    được coi là khớp với hộp dưới ngưỡng ở phía kia nếu đủ điều kiện ("sát ngưỡng").
  * ĐẠT khi mọi hộp score >= 0,05 ở cả hai phía đều được ghép, trừ hộp "sát top-100":
    phía đó có đủ 100 hộp và hộp có thứ hạng >= 91 (10 hộp cuối) -> chỉ thống kê.
  * Hộp không ghép được có score < 0,05: chỉ thống kê.
  * Thống kê bổ sung tại ngưỡng hiển thị 0,60: số hộp mỗi phía, số cặp khớp, số không khớp.
Ảnh có thẻ EXIF Orientation khác 1 được ghi riêng (luồng cũ không xoay theo EXIF).
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

import logospot_core as core

T_FAIL, T_SHOW, IOU_MIN, DS_MAX, TAIL_RANK = 0.05, 0.60, 0.99, 1e-3, 91


def iou1(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match(A, B):
    """A, B: list of (x1,y1,x2,y2,score,cls,rank). Trả dict iA -> (iB, iou, dscore)."""
    pairs, usedB = {}, set()
    for ia in sorted(range(len(A)), key=lambda i: -A[i][4]):
        a = A[ia]; best = None
        for ib, b in enumerate(B):
            if ib in usedB or b[5] != a[5] or abs(a[4] - b[4]) > DS_MAX:
                continue
            o = iou1(a, b)
            if o >= IOU_MIN and (best is None or o > best[1]):
                best = (ib, o, abs(a[4] - b[4]))
        if best:
            pairs[ia] = best; usedB.add(best[0])
    return pairs


def side_stats(X, matched, n_total):
    fail, tail, low = [], [], []
    for i, x in enumerate(X):
        if i in matched:
            continue
        if x[4] < T_FAIL:
            low.append(i)
        elif n_total >= core.TOPK and x[6] >= TAIL_RANK:
            tail.append(i)
        else:
            fail.append(i)
    return fail, tail, low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="thư mục ảnh validation (images/val)")
    ap.add_argument("--ref", required=True, help="det_val_SAHIloc_seed2026.json")
    ap.add_argument("--sel", required=True, help="integ_sel.json (20 ảnh chọn cố định)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="ket_qua/tich_hop")
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    dev = a.device if a.device == "cpu" else int(a.device)
    model = YOLO(a.weights); names = [model.names[i] for i in range(len(model.names))]
    ref = {}
    for d in json.load(open(a.ref)):
        ref.setdefault(d["image_id"], []).append(d)
    sel = json.load(open(a.sel))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, total = [], {"fail_be": 0, "fail_ref": 0, "tail": 0, "low_unmatched": 0, "near_thr_005": 0,
                       "near_thr_060": 0, "show_be": 0, "show_ref": 0, "show_pairs": 0}
    for s in sel:
        p = Path(a.images) / s["file_name"]
        raw = p.read_bytes()
        exif_rot = (Image.open(p).getexif() or {}).get(0x0112, 1)
        img, _ = core.decode(raw)
        P, nt = core.sahi_loc(model, img, dev)
        B = [(*map(float, r[:5]), int(r[5]), k + 1) for k, r in enumerate(P)]
        R = sorted(ref.get(s["image_id"], []), key=lambda d: -d["score"])
        A = [(d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3],
              d["score"], d["category_id"] - 1, k + 1) for k, d in enumerate(R)]
        m = match(B, A); mB = set(m); mA = {v[0] for v in m.values()}
        fb, tb, lb = side_stats(B, mB, len(B)); fa, ta, la = side_stats(A, mA, len(A))
        near = lambda t: sum(1 for ib, (ia, _, _) in m.items() if (B[ib][4] >= t) != (A[ia][4] >= t))
        Bs = {i for i, x in enumerate(B) if x[4] >= T_SHOW}; As = {i for i, x in enumerate(A) if x[4] >= T_SHOW}
        sp = sum(1 for ib, (ia, _, _) in m.items() if ib in Bs and ia in As)
        ious = [v[1] for v in m.values()]; ds = [v[2] for v in m.values()]
        row = {"image_id": s["image_id"], "file_name": s["file_name"], "sha256": hashlib.sha256(raw).hexdigest(),
               "width": img.shape[1], "height": img.shape[0], "exif_orientation": exif_rot, "n_tiles": nt,
               "n_backend": len(B), "n_ref": len(A), "pairs": len(m),
               "fail_backend": len(fb), "fail_ref": len(fa), "tail_top100": len(tb) + len(ta),
               "low_unmatched": len(lb) + len(la), "near_thr_005": near(T_FAIL), "near_thr_060": near(T_SHOW),
               "show_backend": len(Bs), "show_ref": len(As), "show_pairs": sp,
               "show_unmatched_backend": len(Bs) - sp, "show_unmatched_ref": len(As) - sp,
               "min_iou": round(min(ious), 6) if ious else None, "max_dscore": float(max(ds)) if ds else None,
               "pass": len(fb) == 0 and len(fa) == 0,
               "fail_detail": [{"side": "backend", "box": B[i][:6], "rank": B[i][6]} for i in fb] +
                              [{"side": "ref", "box": A[i][:6], "rank": A[i][6]} for i in fa]}
        rows.append(row)
        for k, v in (("fail_be", len(fb)), ("fail_ref", len(fa)), ("tail", row["tail_top100"]),
                     ("low_unmatched", row["low_unmatched"]), ("near_thr_005", row["near_thr_005"]),
                     ("near_thr_060", row["near_thr_060"]), ("show_be", len(Bs)), ("show_ref", len(As)),
                     ("show_pairs", sp)):
            total[k] += v
        print(f"{s['file_name']:28s} {img.shape[1]}x{img.shape[0]} ô={nt:2d} hộp {len(B):3d}/{len(A):3d} "
              f"cặp {len(m):3d} | hỏng {len(fb)}/{len(fa)} | @0,60 {len(Bs)}/{len(As)} khớp {sp} | "
              f"{'ĐẠT' if row['pass'] else 'HỎNG'}", flush=True)
    summary = {"rule": {"fail_threshold": T_FAIL, "show_threshold": T_SHOW, "iou_min": IOU_MIN,
                        "dscore_max": DS_MAX, "tail_rank_from": TAIL_RANK, "topk": core.TOPK},
               "device": str(dev), "torch": torch.__version__, "n_images": len(rows),
               "n_pass": sum(r["pass"] for r in rows), "all_pass": all(r["pass"] for r in rows),
               "exif_rotated_images": [r["file_name"] for r in rows if r["exif_orientation"] not in (1, None)],
               "totals": total, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump({"summary": summary, "images": rows}, open(out / "tich_hop.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    with open(out / "tich_hop.csv", "w", newline="", encoding="utf-8-sig") as f:
        cols = [k for k in rows[0] if k != "fail_detail"]
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    sys.exit(0 if summary["all_pass"] else 1)


if __name__ == "__main__":
    main()
