# -*- coding: utf-8 -*-
"""Chấm điểm RQ2 từ file export Label Studio (JSON).

Chạy trong thư mục 11_RQ2_ngoai_nguon:
    python rq2_cham_diem.py                      # tự lấy file project-*.json mới nhất trong thư mục này
    python rq2_cham_diem.py --export "D:\\...\\project-31-....json" --device cuda

Các bước:
  1. Đọc export Label Studio + rq2_raw/gan_nhan/metadata.csv -> ground truth COCO (gt_ext.json).
     Ảnh trong Label Studio được khớp với metadata theo tên tệp gốc (cột file_goc, dấu cách -> "_").
     Ảnh không có trong metadata (BMW, DHL, FedEx...) bị bỏ qua và được in ra.
  2. Loại các ảnh studio trong EXCLUDE (sửa danh sách nếu cần).
  3. Chạy YOLO26s E7 seed 2026 bằng đúng lõi của prototype (logospot_core): một lượt và SAHI-lọc.
  4. Chấm bằng pycocotools trên 9 lớp chung, so với test FlickrLogos cùng 9 lớp (test_slice),
     Recall tại ngưỡng đã chốt, Recall theo kích thước, bootstrap 1.000 lần.
Kết quả: ket_qua_RQ2/ (gt_ext.json, det_ext_*.json, ket_qua_RQ2.json) và bảng in ra màn hình.
"""
import argparse, csv, glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # ...\Đồ án
PROTO = os.path.join(ROOT, "prototype")
WEIGHTS = os.path.join(ROOT, "training", "logospot_v6", "08_v6_1_E6_E7_test_SAHI",
                       "checkpoint_prototype", "e7_seed2026_best.pt")
GAN_NHAN = os.path.join(HERE, "rq2_raw", "gan_nhan")
TS = os.path.join(HERE, "test_slice")

BRANDS = ["cocacola", "pepsi", "heineken", "carlsberg", "starbucks", "adidas", "apple", "hp", "ford"]
THR = {"single": 0.445, "sahi": 0.60}                                  # ngưỡng hiển thị đã chốt
EXCLUDE = {"rq2_apple_01.jpg", "rq2_hp_01.jpg", "rq2_heineken_05.jpg"}  # ảnh sản phẩm nền studio
SIZES = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e18)}

sys.path.insert(0, HERE)
sys.path.insert(0, PROTO)


def build_gt(export_path, out_path):
    from PIL import Image
    ls = json.load(open(export_path, encoding="utf-8"))
    meta = list(csv.DictReader(open(os.path.join(GAN_NHAN, "metadata.csv"), encoding="utf-8-sig")))
    by_name = {os.path.basename(r["file_goc"]).replace(" ", "_"): r for r in meta}
    classes = open(os.path.join(HERE, "classes.txt"), encoding="utf-8").read().split()
    images, anns, miss, excluded, empty = [], [], [], [], []
    for k, t in enumerate(ls, 1):
        up = t["file_upload"].split("-", 1)[1]
        if up not in by_name:
            miss.append(up); continue
        r = by_name[up]
        if r["file"] in EXCLUDE:
            excluded.append(r["file"]); continue
        done = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not done:
            empty.append(r["file"]); continue
        p = os.path.join(GAN_NHAN, "images", r["file"])
        W, H = Image.open(p).size
        images.append({"id": k, "file_name": p, "width": W, "height": H,
                       "group_id": r.get("group_id") or r["file"], "brand_query": r.get("brand_query", "")})
        for x in done[-1]["result"]:
            if x["type"] != "rectanglelabels":
                continue
            if (x["original_width"], x["original_height"]) != (W, H):
                print("  CẢNH BÁO kích thước lệch:", r["file"], (x["original_width"], x["original_height"]), (W, H))
            v = x["value"]
            if abs(v.get("rotation", 0)) > 1e-6:
                print("  CẢNH BÁO hộp bị xoay, bỏ qua:", r["file"]); continue
            bw, bh = v["width"] / 100 * W, v["height"] / 100 * H
            anns.append({"id": len(anns) + 1, "image_id": k,
                         "category_id": classes.index(v["rectanglelabels"][0]) + 1,
                         "bbox": [v["x"] / 100 * W, v["y"] / 100 * H, bw, bh], "area": bw * bh, "iscrowd": 0})
    gt = {"images": images, "annotations": anns,
          "categories": [{"id": i + 1, "name": n} for i, n in enumerate(classes)]}
    json.dump(gt, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Export: {len(ls)} ảnh trong Label Studio -> giữ {len(images)} ảnh, {len(anns)} hộp")
    print("  Không có trong metadata (bỏ qua):", miss or "-")
    print("  Loại (ảnh studio):", excluded or "-")
    print("  Chưa có annotation:", empty or "-")
    in_ls = {by_name[u]["file"] for u in by_name if u in {t["file_upload"].split("-", 1)[1] for t in ls}}
    not_in_ls = [r["file"] for r in meta if r["file"] not in in_ls]
    print("  Có trong metadata nhưng không có trong Label Studio:", not_in_ls or "-")
    return gt


def infer(gt, device, outdir):
    import torch
    import logospot_core as core
    from ultralytics import YOLO
    if device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    model = YOLO(WEIGHTS)
    out = {}
    for mode in ("single", "sahi"):
        dets, t = [], time.time()
        for im in gt["images"]:
            img, _ = core.decode(open(im["file_name"], "rb").read())
            assert img.shape[1] == im["width"] and img.shape[0] == im["height"], im["file_name"]
            P, _ = core.run(model, img, mode, device)
            for x1, y1, x2, y2, s, c in P:
                dets.append({"image_id": im["id"], "category_id": int(c) + 1,
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
        json.dump(dets, open(os.path.join(outdir, f"det_ext_{mode}.json"), "w"))
        print(f"Suy luận {mode}: {len(dets)} dự đoán, {time.time() - t:.0f} s", flush=True)
        out[mode] = dets
    return out


def recall_by_size(E, g, d, cids, thr):
    res = {}
    for name, (lo, hi) in SIZES.items():
        gs = dict(g, annotations=[a for a in g["annotations"] if lo <= a["area"] < hi])
        res[name] = [len(gs["annotations"]), round(E.recall_at(gs, d, cids, thr)[0], 3) if gs["annotations"] else None]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", help="file JSON export từ Label Studio (mặc định: project-*.json mới nhất trong thư mục này)")
    ap.add_argument("--device", default="cpu", help="cpu hoặc cuda")
    ap.add_argument("--boot", type=int, default=1000, help="số lần bootstrap (0 = bỏ qua)")
    ap.add_argument("--skip-infer", action="store_true", help="dùng lại det_ext_*.json đã có")
    a = ap.parse_args()

    export = a.export
    if not export:
        cand = sorted(glob.glob(os.path.join(HERE, "project-*.json")), key=os.path.getmtime)
        if not cand:
            sys.exit("Không tìm thấy project-*.json trong thư mục này; dùng --export <đường dẫn>.")
        export = cand[-1]
    print("File export:", export)
    outdir = os.path.join(HERE, "ket_qua_RQ2"); os.makedirs(outdir, exist_ok=True)

    import rq2_eval as E
    gt = build_gt(export, os.path.join(outdir, "gt_ext.json"))
    if a.skip_infer:
        dets = {m: json.load(open(os.path.join(outdir, f"det_ext_{m}.json"))) for m in ("single", "sahi")}
    else:
        dets = infer(gt, a.device, outdir)

    gt_ts = json.load(open(os.path.join(TS, "instances_test_fl47.json")))
    det_ts = {"single": json.load(open(os.path.join(TS, "det_test_fl47_full_seed2026.json"))),
              "sahi": json.load(open(os.path.join(TS, "det_test_fl47_SAHIloc_seed2026.json")))}
    names = {c["id"]: c["name"] for c in gt["categories"]}
    R = {}
    for mode in ("single", "sahi"):
        for setname, g0, d0 in (("test", gt_ts, det_ts[mode]), ("vn", gt, dets[mode])):
            g, d, c = E.select(g0, d0, BRANDS)
            s = E.summary(g, d, c, THR[mode])
            s["bysize"] = recall_by_size(E, g, d, c, THR[mode])
            if a.boot:
                print(f"Bootstrap {mode}|{setname} ...", flush=True)
                s["CI"] = E.bootstrap(g, d, c, THR[mode], n=a.boot, seed=0)
            s["per_class_AP"] = {names[k]: round(v, 3) for k, v in s["per_class_AP"].items()}
            s["per_class_R"] = {names[k]: round(v, 3) for k, v in s["per_class_R"].items()}
            R[f"{mode}|{setname}"] = s
    json.dump(R, open(os.path.join(outdir, "ket_qua_RQ2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    f = lambda x: "-" if x is None or x != x else f"{x:.3f}".replace(".", ",")
    ci = lambda s, k: f" [{f(s['CI'][k][0])}-{f(s['CI'][k][1])}]" if s.get("CI") and s["CI"].get(k) else ""
    print("\n=== Bảng 3.12 (một lượt / SAHI-lọc) ===")
    for setname, label in (("test", "Test FlickrLogos (9 lớp)"), ("vn", "Ảnh web bối cảnh VN")):
        s1, s2 = R[f"single|{setname}"], R[f"sahi|{setname}"]
        print(f"{label}: {s1['n_img']} ảnh, {s1['n_box']} hộp ({s1['n_small']} nhỏ), {s1['n_cls']} thương hiệu")
        for k, lab in (("AP50", "mAP@0.5"), ("AP", "mAP@0.5:0.95"), ("APs", "AP-small"), ("Recall", "Recall")):
            print(f"   {lab:13s} {f(s1[k])}{ci(s1, k)}  /  {f(s2[k])}{ci(s2, k)}")
    for mode in ("single", "sahi"):
        s = R[f"{mode}|vn"]
        print(f"\n[{mode}] VN Recall theo kích thước (số hộp, recall):", s["bysize"])
        print(f"[{mode}] VN AP theo lớp:", s["per_class_AP"])
        print(f"[{mode}] VN Recall theo lớp:", s["per_class_R"])
    print("\nĐã lưu:", outdir)


if __name__ == "__main__":
    main()
