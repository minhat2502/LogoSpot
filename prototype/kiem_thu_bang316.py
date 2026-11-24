"""Chạy 8 nhóm kiểm thử của Bảng 2.12 với CHECKPOINT THẬT, qua API (FastAPI TestClient, cùng tiến trình).

Ví dụ (PowerShell, trong thư mục prototype):
  python kiem_thu_bang316.py --weights ..\\training\\logospot_v6\\08_v6_1_E6_E7_test_SAHI\\checkpoint_prototype\\e7_seed2026_best.pt `
      --val D:\\IUH\\TGMT\\"Đồ án"\\DATA_LOGOSPOT_52_20261102_v6_OFFLINE\\images\\val `
      --ref ..\\training\\logospot_v6\\08_v6_1_E6_E7_test_SAHI\\SAHI\\det_val_SAHIloc_seed2026.json --device 0

Ảnh do nhóm tự chụp đặt trong:  anh_kiem_thu\\chuc_nang\\  (một logo, nhiều logo, nhiều thương hiệu)
                                anh_kiem_thu\\am_tinh\\    (không có logo thuộc 52 lớp)
Nhóm Hiệu năng đọc kết quả của bench.py (ket_qua\\do_tre\\do_tre_gpu.json) nếu đã chạy.
Nhóm nào thiếu dữ liệu được ghi "CHƯA CHẠY", không suy đoán.
Kết quả: ket_qua\\kiem_thu\\bang_3_16.json, bang_3_16.csv, anh_ket_qua\\*.jpg (để kiểm tra bằng mắt).
"""
import argparse, base64, csv, hashlib, io, json, os, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["LOGOSPOT_SKIP_LOAD"] = "1"
import app as A  # noqa: E402
import logospot_core as core  # noqa: E402
import integ_test as IT  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".webp")
CASES = []


def case(group, name, expected, actual, status, evidence=""):
    CASES.append({"nhom": group, "ca": name, "mong_doi": expected, "thuc_te": actual, "dat": status,
                  "bang_chung": evidence})
    print(f"[{status:9s}] {group:10s} | {name} | {actual}", flush=True)


def post(c, data, name="a.jpg", mode="sahi", **kw):
    return c.post("/api/predict", files={"file": (name, data, "application/octet-stream")},
                  data={"mode": mode, **{k: str(v).lower() for k, v in kw.items()}})


def save_vis(j, path):
    im = Image.open(io.BytesIO(base64.b64decode(j["image_jpeg_base64"]))).convert("RGB")
    d = ImageDraw.Draw(im); lw = max(2, max(im.size) // 400)
    for k, x in enumerate(j["detections"], 1):
        b = x["bbox_xyxy"]; d.rectangle(b, outline=(230, 30, 30), width=lw)
        d.text((b[0] + 2, max(0, b[1] - 12)), f"{k}.{x['brand_name']} {x['confidence']:.2f}", fill=(230, 30, 30))
    path.parent.mkdir(parents=True, exist_ok=True); im.save(path, quality=90)


def valid_schema(j):
    W, H = j["image_size"]["width"], j["image_size"]["height"]
    for d in j["detections"]:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        if not (0 <= x1 < x2 <= W + 0.5 and 0 <= y1 < y2 <= H + 0.5 and 0 <= d["confidence"] <= 1
                and 0 <= d["brand_id"] < 52 and isinstance(d["brand_name"], str)):
            return False
    return all(k in j for k in ("model_version", "image_size", "detections", "processing_time_ms"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val", required=True, help="thư mục images/val")
    ap.add_argument("--ref", required=True, help="det_val_SAHIloc_seed2026.json")
    ap.add_argument("--sel", default=str(HERE / "integ_sel.json"))
    ap.add_argument("--anh", default=str(HERE / "anh_kiem_thu"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--sha256", default="98ab54dc3de2800f97aef354b54209bdca8df72b671d9c5027466e49d7e0cdf4")
    ap.add_argument("--bench", default=str(HERE / "ket_qua" / "do_tre" / "do_tre_gpu.json"))
    ap.add_argument("--out", default=str(HERE / "ket_qua" / "kiem_thu"))
    a = ap.parse_args()
    out = Path(a.out); vis = out / "anh_ket_qua"
    os.environ["LOGOSPOT_DEVICE"] = a.device
    c = TestClient(A.app)

    # ---------- 8. Khởi động ----------
    G = "Khởi động"
    os.environ["LOGOSPOT_WEIGHTS"] = str(Path(a.weights).with_name("khong_ton_tai.pt")); os.environ.pop("LOGOSPOT_SHA256", None)
    A.load_model(); r = c.get("/api/health")
    case(G, "Thiếu checkpoint", "health 503, báo thiếu checkpoint", f"HTTP {r.status_code}: {r.json().get('error','')[:70]}",
         "ĐẠT" if r.status_code == 503 and "checkpoint" in r.json().get("error", "") else "KHÔNG ĐẠT")
    os.environ["LOGOSPOT_WEIGHTS"] = a.weights; os.environ["LOGOSPOT_SHA256"] = "0" * 64
    A.load_model(); r = c.get("/api/health")
    case(G, "Sai SHA-256 checkpoint", "health 503, không nạp mô hình", f"HTTP {r.status_code}",
         "ĐẠT" if r.status_code == 503 and "SHA-256" in r.json().get("error", "") else "KHÔNG ĐẠT")
    os.environ["LOGOSPOT_SHA256"] = a.sha256
    A.load_model(); r = c.get("/api/health"); h = r.json()
    ok = r.status_code == 200 and h.get("n_classes") == 52 and h.get("sha256") == a.sha256
    case(G, "Nạp đúng checkpoint và mapping", "ready, 52 lớp, SHA-256 khớp manifest",
         f"{h.get('status')}, {h.get('n_classes')} lớp, {str(h.get('sha256'))[:12]}…, {h.get('device')}, nạp {h.get('load_s')} s",
         "ĐẠT" if ok else "KHÔNG ĐẠT", json.dumps(h, ensure_ascii=False))
    if not ok:
        print("Không nạp được mô hình, dừng."); sys.exit(1)
    names = A.S.names

    # ---------- 1. Chức năng ----------
    G = "Chức năng"; fdir = Path(a.anh) / "chuc_nang"
    files = sorted(p for p in fdir.glob("*") if p.suffix.lower() in EXTS) if fdir.exists() else []
    if not files:
        case(G, "Ảnh một logo / nhiều logo / nhiều thương hiệu", "JSON hợp lệ, hộp và nhãn đúng",
             f"Chưa có ảnh trong {fdir}", "CHƯA CHẠY")
    for p in files:
        for mode in ("sahi", "single"):
            j = post(c, p.read_bytes(), p.name, mode).json()
            okj = j.get("ok") and valid_schema(j)
            if okj:
                save_vis(j, vis / "chuc_nang" / f"{p.stem}_{mode}.jpg")
            brands = sorted({d["brand_name"] for d in j.get("detections", [])})
            case(G, f"{p.name} ({mode})", "JSON hợp lệ; hộp/nhãn đúng khi xem ảnh",
                 f"{len(j.get('detections', []))} hộp: {', '.join(brands) or '-'}; {j.get('processing_time_ms', {}).get('pipeline')} ms",
                 "CẦN XEM" if okj else "KHÔNG ĐẠT", str(vis / "chuc_nang" / f"{p.stem}_{mode}.jpg"))

    # ---------- 2. Âm tính ----------
    G = "Âm tính"; ndir = Path(a.anh) / "am_tinh"
    files = sorted(p for p in ndir.glob("*") if p.suffix.lower() in EXTS) if ndir.exists() else []
    if not files:
        case(G, "Ảnh không chứa lớp mục tiêu", "Không lỗi; ghi lại phát hiện sai nếu có", f"Chưa có ảnh trong {ndir}", "CHƯA CHẠY")
    for p in files:
        for mode in ("sahi", "single"):
            r = post(c, p.read_bytes(), p.name, mode); j = r.json()
            fp = [f"{d['brand_name']} {d['confidence']:.2f}" for d in j.get("detections", [])]
            if j.get("ok"):
                save_vis(j, vis / "am_tinh" / f"{p.stem}_{mode}.jpg")
            case(G, f"{p.name} ({mode})", "HTTP 200, không lỗi; phát hiện sai được ghi lại",
                 f"HTTP {r.status_code}; {len(fp)} phát hiện sai{': ' + '; '.join(fp) if fp else ''}",
                 "ĐẠT" if r.status_code == 200 and j.get("ok") else "KHÔNG ĐẠT")

    # ---------- 3. Đầu vào ----------
    G = "Đầu vào"
    sel0 = json.load(open(a.sel))
    sample = Path(a.val) / next(x["file_name"] for x in sel0 if x["file_name"].endswith(".jpg"))
    tests = [("Tệp rỗng", b"", "x.jpg", "empty_file"),
             ("Tệp JPEG hỏng (cắt còn 200 byte)", sample.read_bytes()[:200], "x.jpg", "corrupt_image"),
             ("Tệp văn bản đổi đuôi .jpg", "đây không phải ảnh".encode(), "x.jpg", None),
             ("Ảnh GIF", (lambda b: (Image.new("RGB", (64, 64)).save(b, "GIF"), b.getvalue())[1])(io.BytesIO()), "x.gif", "bad_format")]
    for name, data, fn, code in tests:
        r = post(c, data, fn); j = r.json()
        got = j.get("error", {}).get("code")
        good = (not j.get("ok")) and r.status_code in (400, 413, 415) and (code is None or got == code)
        case(G, name, f"Từ chối, mã lỗi {code or 'corrupt_image/bad_format'}", f"HTTP {r.status_code}, {got}: {j.get('error', {}).get('message')}",
             "ĐẠT" if good else "KHÔNG ĐẠT")

    # ---------- 4. Giới hạn ----------
    G = "Giới hạn"
    def png(w, h):
        b = io.BytesIO(); Image.new("RGB", (w, h), (240, 240, 240)).save(b, "PNG"); return b.getvalue()
    base = png(64, 64); lim = A.MAX_BYTES
    for name, data, want in [("Tệp đúng 10 MiB", base + b"\0" * (lim - len(base)), 200),
                             ("Tệp 10 MiB + 1 byte", base + b"\0" * (lim - len(base) + 1), 413),
                             ("Ảnh 4096 x 64 px", png(4096, 64), 200),
                             ("Ảnh 4097 x 64 px", png(4097, 64), 413),
                             ("Ảnh 64 x 4097 px", png(64, 4097), 413)]:
        r = post(c, data, "g.png", "sahi", return_image=False); j = r.json()
        extra = f", {j['n_tiles']} ô, không thu nhỏ ({j['image_size']['width']}x{j['image_size']['height']})" if r.status_code == 200 else f", {j['error']['code']}"
        case(G, name, f"HTTP {want}", f"HTTP {r.status_code}{extra}", "ĐẠT" if r.status_code == want else "KHÔNG ĐẠT")

    # ---------- 5. Tọa độ ----------
    G = "Tọa độ"
    base_img = Image.open(sample).convert("RGB")
    def enc(im, orient=None):
        # PNG (không nén mất dữ liệu) để ảnh sau chuẩn hóa EXIF trùng từng điểm ảnh với ảnh gốc
        b = io.BytesIO()
        if orient:
            ex = Image.Exif(); ex[0x0112] = orient; im.save(b, "PNG", exif=ex.tobytes())
        else:
            im.save(b, "PNG")
        return b.getvalue()
    # ảnh lưu đã xoay ngược + thẻ EXIF -> sau chuẩn hóa phải trùng ảnh gốc từng điểm ảnh
    variants = [("Ảnh ngang (gốc)", base_img, None), ("Ảnh dọc (xoay 90°, không EXIF)", base_img.transpose(Image.ROTATE_270), None),
                ("EXIF Orientation=6", base_img.transpose(Image.ROTATE_90), 6),
                ("EXIF Orientation=3", base_img.transpose(Image.ROTATE_180), 3),
                ("EXIF Orientation=8", base_img.transpose(Image.ROTATE_270), 8)]
    ref_j = None
    for name, im, orient in variants:
        data = enc(im, orient)
        j = post(c, data, "t.png", "sahi", raw_output=True).json()
        save_vis(j, vis / "toa_do" / f"{name.split(' ')[0]}_{orient or 0}.jpg")
        if ref_j is None:
            ref_j = j; case(G, name, "Hộp nằm trong ảnh hiển thị", f"{len(j['detections'])} hộp, {j['image_size']}",
                            "ĐẠT" if valid_schema(j) else "KHÔNG ĐẠT"); continue
        if orient is None:
            ok = valid_schema(j) and j["image_size"] == {"width": ref_j["image_size"]["height"], "height": ref_j["image_size"]["width"]}
            case(G, name, "Kích thước hoán đổi, hộp nằm trong ảnh", f"{j['image_size']}, {len(j['detections'])} hộp",
                 "ĐẠT" if ok else "KHÔNG ĐẠT"); continue
        # sau chuẩn hóa EXIF, ảnh trùng ảnh gốc từng điểm ảnh -> hộp phải trùng
        same_size = j["image_size"] == ref_j["image_size"]
        A_ = [(*d["bbox_xyxy"], d["confidence"], d["brand_id"], 0) for d in ref_j["detections"]]
        B_ = [(*d["bbox_xyxy"], d["confidence"], d["brand_id"], 0) for d in j["detections"]]
        hi = lambda X: [x for x in X if x[4] >= 0.05]
        m = IT.match(hi(B_), hi(A_)) if same_size else {}
        frac = len(m) / max(1, max(len(hi(A_)), len(hi(B_))))
        case(G, name, "Kích thước = ảnh gốc; hộp score ≥ 0,05 trùng ảnh gốc (IoU ≥ 0,99)",
             f"{j['image_size']}; khớp {len(m)}/{len(hi(A_))} hộp",
             "ĐẠT" if same_size and frac == 1.0 else "KHÔNG ĐẠT")

    # ---------- 6. Tích hợp ----------
    G = "Tích hợp"
    ref = {}
    for d in json.load(open(a.ref)):
        ref.setdefault(d["image_id"], []).append(d)
    sel = json.load(open(a.sel)); n_pass = 0; tot = {"cap": 0, "sat_nguong": 0, "show_be": 0, "show_ref": 0, "show_pairs": 0}
    detail = []
    for s in sel:
        p = Path(a.val) / s["file_name"]
        j = post(c, p.read_bytes(), p.name, "sahi", raw_output=True, return_image=False).json()
        B = [(*d["bbox_xyxy"], d["confidence"], d["brand_id"], k + 1) for k, d in enumerate(j["detections"])]
        R = sorted(ref.get(s["image_id"], []), key=lambda d: -d["score"])
        Rr = [(d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3], d["score"],
               d["category_id"] - 1, k + 1) for k, d in enumerate(R)]
        m = IT.match(B, Rr); fb, _, _ = IT.side_stats(B, set(m), len(B)); fa, _, _ = IT.side_stats(Rr, {v[0] for v in m.values()}, len(Rr))
        near = sum(1 for ib, (ia, _, _) in m.items() for t in (0.05, 0.60) if (B[ib][4] >= t) != (Rr[ia][4] >= t))
        sb = {i for i, x in enumerate(B) if x[4] >= 0.6}; sr = {i for i, x in enumerate(Rr) if x[4] >= 0.6}
        sp = sum(1 for ib, (ia, _, _) in m.items() if ib in sb and ia in sr)
        n_pass += (not fb and not fa)
        for k, v in (("cap", len(m)), ("sat_nguong", near), ("show_be", len(sb)), ("show_ref", len(sr)), ("show_pairs", sp)):
            tot[k] += v
        detail.append({"file": s["file_name"], "pairs": len(m), "fail_backend": len(fb), "fail_ref": len(fa)})
    case(G, f"{len(sel)} ảnh validation, SAHI-lọc, conf 0,001 so với luồng đã chấm AP",
         "Mọi hộp score ≥ 0,05 ghép được (cùng nhãn, IoU ≥ 0,99, |Δscore| ≤ 1e-3)",
         f"{n_pass}/{len(sel)} ảnh đạt; {tot['cap']} cặp; sát ngưỡng {tot['sat_nguong']}; tại 0,60: {tot['show_pairs']}/{tot['show_ref']} hộp khớp",
         "ĐẠT" if n_pass == len(sel) else "KHÔNG ĐẠT", json.dumps(detail))

    # ---------- 7. Hiệu năng ----------
    G = "Hiệu năng"
    bp = Path(a.bench)
    if not bp.exists():
        case(G, "Batch 1, chuỗi ảnh validation", "Toàn luồng ≤ 1000 ms trên GPU hoặc báo độ lệch",
             f"Chưa có {bp.name} (chạy bench.py trước)", "CHƯA CHẠY")
    else:
        b = json.load(open(bp)); env = b.get("env", {})
        for mode, res in b["results"].items():
            for g, st in res.items():
                pe = st.get("pipeline_ms", {})
                if not pe.get("n"):
                    case(G, f"{mode}, {g}", "≤ 1000 ms", "n = 0", "CHƯA CHẠY"); continue
                case(G, f"{mode}, {g} (n={pe['n']}, {env.get('gpu', env.get('device'))})", f"Toàn luồng ≤ {b['target_ms']:.0f} ms",
                     f"trung vị {pe['median_ms']} ms, P95 {pe['p95_ms']} ms, max {pe['max_ms']} ms, {pe['n_over_target']} ảnh vượt",
                     "ĐẠT" if pe["n_over_target"] == 0 else "BÁO ĐỘ LỆCH")

    out.mkdir(parents=True, exist_ok=True)
    meta = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "health": c.get("/api/health").json(),
            "note": "CẦN XEM = đã chạy, chờ người kiểm tra ảnh trong anh_ket_qua; CHƯA CHẠY = thiếu dữ liệu đầu vào."}
    json.dump({"meta": meta, "cases": CASES}, open(out / "bang_3_16.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out / "bang_3_16.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(CASES[0])); w.writeheader(); w.writerows(CASES)
    print(f"\nĐã lưu {out / 'bang_3_16.csv'}")


if __name__ == "__main__":
    main()
