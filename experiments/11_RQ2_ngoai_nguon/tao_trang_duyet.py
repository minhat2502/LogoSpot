"""Tạo trang duyệt ảnh RQ2 theo thứ tự NGẪU NHIÊN (seed 0) cho từng thương hiệu.

Chạy sau RQ2_01_thu_anh.ipynb, trong thư mục 11_RQ2_ngoai_nguon:
    python tao_trang_duyet.py
Mở rq2_raw\\duyet\\<thuong_hieu>.html bằng trình duyệt:
  - tick "Giữ" cho ảnh nhìn thấy logo thương hiệu đó và chụp tại Việt Nam;
  - duyệt lần lượt từ trên xuống, dừng khi đã đủ 20 NHÓM (bộ đếm ở đầu trang);
  - bấm "Lưu kết quả" -> tải về duyet_<thuong_hieu>.csv, chép vào rq2_raw\\duyet\\.
Sau đó chạy:  python tao_trang_duyet.py --gop   -> ghi cột keep vào metadata.csv và chép ảnh giữ lại
sang rq2_raw\\da_duyet\\images\\ (để đưa vào Label Studio).
Thứ tự ngẫu nhiên + dừng theo số nhóm giúp không thiên về ảnh dễ; KHÔNG dùng mô hình để lọc.
"""
import argparse, csv, html, json, random, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "rq2_raw"
TARGET_GROUPS = 20


def load_rows():
    with open(ROOT / "metadata.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build():
    rows = [r for r in load_rows() if not r.get("dup_of")]
    out = ROOT / "duyet"; out.mkdir(exist_ok=True)
    by = {}
    for r in rows:
        by.setdefault(r["brand_query"], []).append(r)
    for brand, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["file"]); random.Random(0).shuffle(rs)
        items = []
        for k, r in enumerate(rs, 1):
            note = r.get("note") or ""
            meta = f"{r['source']} · {r.get('captured_at','')} · {html.escape(r.get('poi_name') or '')} {html.escape(note)}"
            items.append(f'''<div class="it" data-file="{html.escape(r['file'])}" data-group="{html.escape(r['group_id'])}">
<div class="hd"><b>#{k}</b> <label><input type="checkbox" class="keep"> Giữ</label>
<a href="{html.escape(r['page_url'])}" target="_blank">nguồn</a> <span class="g">{html.escape(r['group_id'])}</span></div>
<img loading="lazy" src="../images/{html.escape(r['file'])}"><div class="mt">{meta}</div></div>''')
        page = f'''<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Duyệt {brand}</title>
<style>body{{font-family:Segoe UI,sans-serif;margin:0;background:#f4f5f7}}
#bar{{position:sticky;top:0;background:#fff;padding:10px 16px;border-bottom:1px solid #ddd;z-index:2}}
#grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:12px;padding:12px}}
.it{{background:#fff;border:2px solid #ddd;border-radius:6px;padding:6px}} .it.on{{border-color:#2e7d32}}
.it img{{width:100%;cursor:zoom-in}} .it img.big{{position:fixed;inset:0;width:100%;height:100%;object-fit:contain;background:#000d;z-index:9;cursor:zoom-out}}
.hd{{display:flex;gap:12px;align-items:center;font-size:14px}} .g{{color:#888;font-size:12px}} .mt{{font-size:12px;color:#666}}
button{{padding:6px 14px}}</style></head><body>
<div id="bar"><b>{brand}</b> — {len(rs)} ảnh (thứ tự ngẫu nhiên). Đã giữ: <b id="ni">0</b> ảnh / <b id="ng">0</b> nhóm
(mục tiêu {TARGET_GROUPS} nhóm). Bấm ảnh để phóng to. <button id="save">Lưu kết quả (CSV)</button>
<span style="color:#888">Chỉ giữ ảnh NHÌN THẤY logo {brand} và chụp tại Việt Nam.</span></div>
<div id="grid">{''.join(items)}</div>
<script>
const KEY='duyet_{brand}';const st=JSON.parse(localStorage.getItem(KEY)||'{{}}');
const its=[...document.querySelectorAll('.it')];
function upd(){{const on=its.filter(i=>i.querySelector('.keep').checked);document.getElementById('ni').textContent=on.length;
document.getElementById('ng').textContent=new Set(on.map(i=>i.dataset.group)).size;
its.forEach(i=>i.classList.toggle('on',i.querySelector('.keep').checked));}}
its.forEach(i=>{{const c=i.querySelector('.keep');c.checked=!!st[i.dataset.file];
c.addEventListener('change',()=>{{st[i.dataset.file]=c.checked;try{{localStorage.setItem(KEY,JSON.stringify(st))}}catch(e){{}};upd();}});
i.querySelector('img').addEventListener('click',e=>e.target.classList.toggle('big'));}});upd();
document.getElementById('save').onclick=()=>{{let s='file,keep\\n';its.forEach(i=>s+=i.dataset.file+','+(i.querySelector('.keep').checked?1:0)+'\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+s],{{type:'text/csv'}}));a.download='duyet_{brand}.csv';a.click();}};
</script></body></html>'''
        (out / f"{brand}.html").write_text(page, encoding="utf-8")
        print(f"{brand:10s} {len(rs):4d} ảnh, {len({r['group_id'] for r in rs}):3d} nhóm -> duyet/{brand}.html")


def merge():
    rows = load_rows(); keep = {}
    for f in (ROOT / "duyet").glob("duyet_*.csv"):
        with open(f, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                keep[r["file"]] = r["keep"]
    for r in rows:
        r["keep"] = keep.get(r["file"], r.get("keep", ""))
    with open(ROOT / "metadata.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    dst = ROOT / "da_duyet" / "images"; dst.mkdir(parents=True, exist_ok=True)
    kept = [r for r in rows if r["keep"] == "1"]
    for r in kept:
        shutil.copy2(ROOT / "images" / r["file"], dst / Path(r["file"]).name)
    shutil.copy2(ROOT / "metadata.csv", ROOT / "da_duyet" / "metadata.csv")
    by = {}
    for r in kept:
        by.setdefault(r["brand_query"], set()).add(r["group_id"])
    for b, g in sorted(by.items()):
        print(f"{b:10s} {sum(1 for r in kept if r['brand_query']==b):4d} ảnh giữ, {len(g):3d} nhóm{'  ✓' if len(g) >= TARGET_GROUPS else ''}")
    print(f"Đã chép {len(kept)} ảnh vào {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gop", action="store_true")
    merge() if ap.parse_args().gop else build()
