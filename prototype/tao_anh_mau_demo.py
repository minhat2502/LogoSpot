"""Tạo bộ 24 ảnh mẫu có nhãn cho buổi trình diễn (chạy một lần).

Rút ngẫu nhiên (seed 2026) 12 ảnh Việt Nam và 12 ảnh quốc tế từ tập TEST v6.1, chỉ lấy ảnh có ít nhất
một hộp và thỏa giới hạn tải lên (<= 10 MiB, cạnh dài <= 4.096 px). Không chọn tay để tránh chọn ảnh
"đẹp" cho mô hình. Chép ảnh vào anh_mau_demo/ và ghi anh_mau_demo/anh_mau_demo.json kèm nhãn (xyxy).

  python tao_anh_mau_demo.py --data "D:\\IUH\\TGMT\\Đồ án"
"""
import argparse, hashlib, json, random, shutil
from collections import defaultdict
from pathlib import Path

SEED, N_PER_GROUP = 2026, 12
MAX_BYTES, MAX_SIDE = 10 * 1024 * 1024, 4096
ANN = "RA_SOAT_V6_1/v6_1_overlay_final/annotations/instances_test.json"
IMG = "DATA_LOGOSPOT_52_20261102_v6_OFFLINE/images/test"


def build(data_root, out_dir):
    data_root, out_dir = Path(data_root), Path(out_dir)
    coco = json.loads((data_root / ANN).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = defaultdict(list)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        boxes[a["image_id"]].append({"brand_name": names[a["category_id"]],
                                     "bbox_xyxy": [round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)]})
    pools = {"vn": [], "qt": []}
    for im in sorted(coco["images"], key=lambda i: i["file_name"]):
        p = data_root / IMG / im["file_name"]
        if boxes[im["id"]] and max(im["width"], im["height"]) <= MAX_SIDE and p.stat().st_size <= MAX_BYTES:
            pools["qt" if im["source"] == "FlickrLogos47" else "vn"].append(im)
    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for group in ("vn", "qt"):
        for k, im in enumerate(rng.sample(pools[group], N_PER_GROUP), 1):
            src = data_root / IMG / im["file_name"]
            shutil.copy2(src, out_dir / im["file_name"])
            samples.append({"id": f"{group}{k:02d}", "file": im["file_name"], "group": group,
                            "width": im["width"], "height": im["height"], "gt": boxes[im["id"]],
                            "sha256": hashlib.sha256(src.read_bytes()).hexdigest()})
    meta = {"mo_ta": "Ảnh mẫu có nhãn cho trình diễn prototype, rút ngẫu nhiên từ test v6.1",
            "seed": SEED, "nguon_nhan": ANN, "nguon_anh": IMG,
            "so_anh_hop_le": {g: len(v) for g, v in pools.items()}, "samples": samples}
    (out_dir / "anh_mau_demo.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "anh_mau_demo"))
    a = ap.parse_args()
    m = build(a.data, a.out)
    print(f"{len(m['samples'])} ảnh mẫu ({m['so_anh_hop_le']} ảnh hợp lệ) -> {a.out}")
