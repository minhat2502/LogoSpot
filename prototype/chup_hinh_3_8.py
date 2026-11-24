# -*- coding: utf-8 -*-
"""Chụp ba ảnh giao diện cho Hình 3.8 từ server LogoSpot đang chạy (chay_demo.bat).

Cách dùng (PowerShell, thư mục prototype; server phải đang chạy bằng chay_demo.bat):
    .\\.venv\\Scripts\\python.exe -m pip install playwright      # chỉ lần đầu, dùng Edge có sẵn nên không tải trình duyệt
    .\\.venv\\Scripts\\python.exe chup_hinh_3_8.py

Mỗi ảnh được gửi 3 lần liên tiếp và chụp ở lần thứ 3 (bỏ chi phí lần chạy đầu), cửa sổ 1920x1080.
Kết quả: ..\\bao_cao\\hinh_moi\\Hinh_3_8a/b/c_*.png + Hinh_3_8_nguon_va_phep_do_v2.json
"""
import argparse, hashlib, json, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "bao_cao" / "hinh_moi"
CASES = [
    ("a", "Hinh_3_8a_nhieu_thuong_hieu.png", HERE / "anh_kiem_thu/chuc_nang/pepla.jpg", "sahi"),
    ("b", "Hinh_3_8b_SAHI_logo_nho.png", HERE / "anh_kiem_thu/chuc_nang/vina.jpg", "sahi"),
    ("c", "Hinh_3_8c_am_tinh.png", HERE / "anh_kiem_thu/am_tinh/cay.jpg", "sahi"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--channel", default="msedge", help="msedge (Edge có sẵn trên Windows) hoặc chromium")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-gpu-check", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        h = json.load(op.open(a.url + "/api/health", timeout=5))
    except Exception as e:
        sys.exit(f"Không kết nối được {a.url}. Hãy bấm chay_demo.bat trước. ({e})")
    if not h.get("ok"):
        sys.exit(f"Server chưa sẵn sàng: {h}")
    if not a.no_gpu_check and "RTX" not in str(h.get("device")):
        sys.exit(f"Server không chạy trên GPU RTX ({h.get('device')}); Hình 3.8 cần chụp trên máy trình diễn.")
    print("Server:", h.get("device"), h.get("sha256", "")[:12])

    from playwright.sync_api import sync_playwright
    log = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "health": h, "cases": []}
    with sync_playwright() as p:
        kw = {"channel": a.channel} if a.channel != "chromium" else {}
        br = p.chromium.launch(**kw)
        for key, name, src, mode in CASES:
            if not src.exists():
                print("THIẾU ảnh:", src); continue
            pg = br.new_page(viewport={"width": 1920, "height": 1080})
            pg.goto(a.url); pg.wait_for_selector("#health.ready", timeout=30000)
            pg.set_input_files("#file", str(src))
            pg.check(f"input[name=mode][value={mode}]")
            runs = []
            for i in range(a.repeat):
                with pg.expect_response(lambda r: r.url.endswith("/api/predict"), timeout=120000) as resp:
                    pg.click("#run")
                j = resp.value.json()
                pg.wait_for_function("document.querySelector('#m-browser').textContent.trim() !== '—'", timeout=60000)
                pg.wait_for_selector("#busy", state="hidden")
                runs.append({"pipeline_ms": j.get("processing_time_ms", {}).get("pipeline"),
                             "n_tiles": j.get("n_tiles"), "count": len(j.get("detections", []))})
                print(f"  {key} lần {i + 1}: {runs[-1]}")
            pg.wait_for_timeout(300)
            pg.screenshot(path=str(out / name))
            log["cases"].append({"case": key, "source": str(src),
                                 "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                                 "mode": mode, "screenshot": name, "runs": runs, "captured_run": len(runs),
                                 "detections": j.get("detections")})
            print("Đã lưu", out / name)
            pg.close()
        br.close()
    json.dump(log, open(out / "Hinh_3_8_nguon_va_phep_do_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Xong.")


if __name__ == "__main__":
    main()
