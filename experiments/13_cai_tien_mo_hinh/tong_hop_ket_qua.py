"""Tổng hợp kết quả các thí nghiệm cải tiến và áp quy tắc nhận đã ghi trước (QUY_TAC_NHAN_CAI_TIEN.json).

Đặt các file *_artifacts.zip tải từ Kaggle vào thư mục ket_qua/ rồi chạy:  python tong_hop_ket_qua.py
"""
import json
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULE = json.loads((HERE / "QUY_TAC_NHAN_CAI_TIEN.json").read_text(encoding="utf8"))
E7 = {int(k): v for k, v in RULE["moc_E7_validation_v6_1"].items()}

rows = defaultdict(dict)
def read_receipt(path):
    """receipt.json trong *_artifacts.zip, hoặc trong file zip Output tải từ Kaggle (có thể lồng *_artifacts.zip)."""
    import io
    with zipfile.ZipFile(path) as f:
        rc = [n for n in f.namelist() if n.endswith("receipt.json")]
        if rc:
            return json.loads(f.read(rc[0]))
        inner = [n for n in f.namelist() if n.endswith("_artifacts.zip")]
        if inner:
            with zipfile.ZipFile(io.BytesIO(f.read(inner[0]))) as g:
                rc = [n for n in g.namelist() if n.endswith("receipt.json")]
                if rc:
                    return json.loads(g.read(rc[0]))
    return None


def all_receipts():
    """Nguồn: file zip (Output Kaggle hoặc *_artifacts.zip) hoặc file receipt*.json tải riêng (nhẹ, chỉ vài KB)."""
    for z in sorted((HERE / "ket_qua").glob("*.zip")):
        r = read_receipt(z)
        if r is not None:
            yield z, r
    for j in sorted((HERE / "ket_qua").glob("*receipt*.json")):
        try:
            yield j, json.loads(j.read_text(encoding="utf8"))
        except Exception:
            print("Không đọc được", j.name)


for z, r in all_receipts():
    s = r.get("summary", {})
    exp = s.get("ct_exp") or (r.get("cai_tien") or {}).get("exp")
    if not exp or r.get("status") != "COMPLETED":
        print("Bỏ qua (chưa xong hoặc không phải thí nghiệm cải tiến):", z.name)
        continue
    rows[exp][int(s["seed"])] = s

print(f"{'Thí nghiệm':16s} {'seed':>5s} {'mAP':>7s} {'ΔmAP':>7s} {'VN':>7s} {'ΔVN':>7s} {'APs':>7s} {'SAHI AP':>8s} {'ΔSAHI*':>7s} {'ms':>6s}")
verdict = {}
for exp, by_seed in rows.items():
    d_map, d_vn, d_sahi, ok_each = [], [], [], True
    for seed in sorted(by_seed):
        s, e = by_seed[seed], E7.get(seed)
        if e is None:
            continue
        dm, dv = s["val_mAP50_95"] - e["mAP50_95"], s["val_mAP50_95_VN"] - e["VN"]
        ds = (s["coco_sahi_AP"] - s["E7_coco_sahi_AP"]) if "E7_coco_sahi_AP" in s else None
        d_map.append(dm); d_vn.append(dv); ok_each &= dm >= 0
        if ds is not None:
            d_sahi.append(ds)
        print(f"{exp:16s} {seed:5d} {s['val_mAP50_95']:7.4f} {dm:+7.4f} {s['val_mAP50_95_VN']:7.4f} {dv:+7.4f} {s['val_AP_small']:7.4f} "
              f"{s.get('coco_sahi_AP', float('nan')):8.4f} {ds if ds is not None else float('nan'):+7.4f} {s['latency_ms']:6.1f}")
    if len(d_map) == 2:
        m, v = sum(d_map) / 2, sum(d_vn) / 2
        dat = m >= RULE["nguong"]["delta_mAP_tb_2_seed"] and v >= 0 and ok_each
        verdict[exp] = {"delta_mAP_tb": round(m, 4), "delta_VN_tb": round(v, 4), "khong_seed_nao_thap_hon_E7": ok_each,
                        "delta_SAHI_tb": round(sum(d_sahi) / len(d_sahi), 4) if len(d_sahi) == 2 else None,
                        "DAT_quy_tac_chinh": dat}
if "K5_p2ft" in rows and "E7ft_ref" in rows:
    print("\nK5_p2ft so với đối chứng E7ft_ref (quy tắc riêng của K5):")
    dk = []
    for seed in sorted(set(rows["K5_p2ft"]) & set(rows["E7ft_ref"])):
        a, b = rows["K5_p2ft"][seed], rows["E7ft_ref"][seed]
        d = {k: a[k] - b[k] for k in ("val_mAP50_95", "val_mAP50_95_VN", "val_AP_small", "coco_sahi_AP") if k in a and k in b}
        dk.append(d)
        print(f"  seed {seed}: " + "  ".join(f"Δ{k} {v:+.4f}" for k, v in d.items()))
    if len(dk) == 2:
        m = sum(d["val_mAP50_95"] for d in dk) / 2; v = sum(d["val_mAP50_95_VN"] for d in dk) / 2
        verdict["K5_p2ft_vs_E7ft_ref"] = {"delta_mAP_tb": round(m, 4), "delta_VN_tb": round(v, 4),
                                          "DAT": m >= 0.005 and v >= 0 and all(d["val_mAP50_95"] >= 0 for d in dk)}
print("\n* ΔSAHI: so với E7 cùng seed đo trong cùng notebook (cần Input LOGOSPOT_E7_BEST).")
print(json.dumps(verdict, ensure_ascii=False, indent=2))
(HERE / "ket_qua" / "tong_hop.json").write_text(json.dumps({"rows": rows, "verdict": verdict}, ensure_ascii=False, indent=2, default=str), encoding="utf8")
