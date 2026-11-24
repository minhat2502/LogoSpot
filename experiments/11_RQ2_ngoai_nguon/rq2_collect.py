# Thu ảnh ứng viên cho RQ2: thương hiệu quốc tế chụp tại Việt Nam.
# Nguồn: (A) Mapillary quanh điểm POI OpenStreetMap có tag brand; (B) Flickr ảnh CC có geotag trong Việt Nam;
#        (C) Wikimedia Commons (tìm theo từ khóa, giữ ảnh có tọa độ trong Việt Nam).
# KHÔNG dùng mô hình để lọc ảnh (tránh thiên lệch chọn mẫu). Rà soát thủ công sau khi tải.
import csv, io, json, math, os, re, time, hashlib
from pathlib import Path
import requests
from PIL import Image, ImageOps

VN_BBOX = (102.14, 8.18, 109.47, 23.39)   # lon_min, lat_min, lon_max, lat_max
UA = {"User-Agent": "LogoSpot-thesis-RQ2/1.0 (academic, non-commercial)"}
S = requests.Session(); S.headers.update(UA)


def log(*a):
    print(*a, flush=True)


def get_json(url, params=None, tries=4, wait=2.0, **kw):
    for k in range(tries):
        try:
            r = S.get(url, params=params, timeout=90, **kw)
            if r.status_code == 200:
                return r.json()
            log(f"  HTTP {r.status_code} {url.split('?')[0]} :: {r.text[:300]}")
            if r.status_code in (400, 401, 403):
                return {"_error": r.status_code, "_text": r.text[:500]}
        except Exception as e:
            log(f"  lỗi mạng {type(e).__name__}: {e}")
        time.sleep(wait * (k + 1))
    return {"_error": "retry"}


def in_vn(lat, lon):
    return lat is not None and lon is not None and VN_BBOX[1] <= lat <= VN_BBOX[3] and VN_BBOX[0] <= lon <= VN_BBOX[2]


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2); dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def save_image(url, path, max_side=None):
    """Tải, chuẩn hóa hướng EXIF rồi lưu JPEG không EXIF (tránh lệch tọa độ khi gán nhãn)."""
    if not url:
        return None
    try:
        r = S.get(url, timeout=120)
        if r.status_code != 200:
            return None
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, "JPEG", quality=95)
        return im.size
    except Exception as e:
        log(f"  không tải được {url[:80]}: {e}")
        return None


# ---------------- (A) OpenStreetMap POI -> Mapillary ----------------
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


def osm_pois(word, tags=("brand", "name", "operator")):
    """POI trong Việt Nam có tag (brand/name/operator) chứa đúng từ `word` (không phân biệt hoa thường)."""
    rx = f"(^|[^A-Za-z]){word}([^A-Za-z]|$)"
    body = "\n".join(f'  nwr(area.vn)["{t}"~"{rx}",i];' for t in tags)
    q = f"""[out:json][timeout:240];
area["ISO3166-1"="VN"][admin_level=2]->.vn;
(
{body}
);
out center tags;"""
    for url in OVERPASS:
        try:
            r = S.post(url, data={"data": q}, timeout=300)
            if r.status_code == 200:
                out = []
                for e in r.json().get("elements", []):
                    lat = e.get("lat", e.get("center", {}).get("lat"))
                    lon = e.get("lon", e.get("center", {}).get("lon"))
                    if lat is None:
                        continue
                    t = e.get("tags", {})
                    out.append({"osm_id": f"{e['type'][0]}{e['id']}", "lat": lat, "lon": lon,
                                "name": t.get("name", ""), "brand": t.get("brand", ""),
                                "kind": t.get("amenity") or t.get("shop") or t.get("office") or t.get("building") or ""})
                return out
            log(f"  Overpass {url}: HTTP {r.status_code}")
        except Exception as e:
            log(f"  Overpass {url}: {e}")
    return []


MLY_FIELDS = "id,thumb_2048_url,captured_at,computed_geometry,geometry,compass_angle,computed_compass_angle,sequence,is_pano,creator"


def mapillary_near(token, lat, lon, radius_m=45, fields=MLY_FIELDS):
    d = radius_m / 111320.0
    dl = d / max(math.cos(math.radians(lat)), 0.2)
    params = {"access_token": token, "fields": fields, "limit": 200,
              "bbox": f"{lon - dl:.6f},{lat - d:.6f},{lon + dl:.6f},{lat + d:.6f}"}
    js = get_json("https://graph.mapillary.com/images", params)
    if js.get("_error") and "creator" in fields:          # một số tài khoản không được hỏi 'creator'
        return mapillary_near(token, lat, lon, radius_m, fields.replace(",creator", ""))
    return js.get("data", [])


def mapillary_for_brand(cls, word, tags, token, out_dir, rows, max_poi=150, per_poi=3,
                        r_max=40, r_min=3, fov=50, sleep=0.05):
    pois = osm_pois(word, tags)
    log(f"[{cls}] OSM: {len(pois)} POI")
    for poi in pois[:max_poi]:
        imgs = mapillary_near(token, poi["lat"], poi["lon"], r_max + 5)
        cand = []
        for im in imgs:
            if im.get("is_pano"):
                continue
            g = (im.get("computed_geometry") or im.get("geometry") or {}).get("coordinates")
            ang = im.get("computed_compass_angle", im.get("compass_angle"))
            if not g or ang is None:
                continue
            lon, lat = g
            dist = haversine(lat, lon, poi["lat"], poi["lon"])
            if not (r_min <= dist <= r_max):
                continue
            da = angdiff(ang, bearing(lat, lon, poi["lat"], poi["lon"]))
            if da > fov:
                continue
            cand.append((dist + 0.5 * da, dist, da, lat, lon, im))
        cand.sort(key=lambda x: x[0])
        seen_seq, k = set(), 0
        for _, dist, da, lat, lon, im in cand:
            if k >= per_poi:
                break
            if im.get("sequence") in seen_seq:       # mỗi chuỗi chụp lấy 1 ảnh
                continue
            url = im.get("thumb_2048_url")
            if not url:
                continue
            fn = out_dir / cls / f"mly_{im['id']}.jpg"
            size = fn.exists() or save_image(url, fn)
            if not size:
                continue
            seen_seq.add(im.get("sequence")); k += 1
            cr = im.get("creator") or {}
            rows.append({"file": f"{cls}/{fn.name}", "brand_query": cls, "source": "mapillary",
                         "src_id": im["id"], "page_url": f"https://www.mapillary.com/app/?pKey={im['id']}",
                         "lat": round(lat, 6), "lon": round(lon, 6),
                         "captured_at": time.strftime("%Y-%m-%d", time.gmtime(im.get("captured_at", 0) / 1000)),
                         "author": cr.get("username", "") if isinstance(cr, dict) else str(cr),
                         "license": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                         "group_id": f"osm_{poi['osm_id']}", "poi_osm_id": poi["osm_id"], "poi_name": poi["name"],
                         "dist_m": round(dist, 1), "angle_diff": round(da, 1)})
        time.sleep(sleep)
    return pois


# ---------------- (B) Flickr ----------------
FLICKR_LIC = {"1": "CC BY-NC-SA 2.0", "2": "CC BY-NC 2.0", "3": "CC BY-NC-ND 2.0", "4": "CC BY 2.0",
              "5": "CC BY-SA 2.0", "6": "CC BY-ND 2.0", "9": "CC0 1.0", "10": "Public Domain Mark"}


def flickr_for_brand(cls, terms, key, out_dir, rows, licenses="1,2,3,4,5,6,9,10", max_pages=4, max_side=2048):
    seen = set()
    for term in terms:
        for page in range(1, max_pages + 1):
            js = get_json("https://api.flickr.com/services/rest/", {
                "method": "flickr.photos.search", "api_key": key, "text": term,
                "bbox": ",".join(map(str, VN_BBOX)), "has_geo": 1, "license": licenses, "content_type": 1,
                "media": "photos", "extras": "geo,license,owner_name,date_taken,url_k,url_h,url_l,url_c",
                "per_page": 250, "page": page, "format": "json", "nojsoncallback": 1})
            ph = (js.get("photos") or {})
            lst = ph.get("photo", [])
            if js.get("stat") == "fail":
                log(f"  Flickr lỗi: {js}"); return
            for p in lst:
                if p["id"] in seen:
                    continue
                seen.add(p["id"])
                lat, lon = float(p.get("latitude", 0) or 0), float(p.get("longitude", 0) or 0)
                if not in_vn(lat, lon):
                    continue
                url = p.get("url_k") or p.get("url_h") or p.get("url_l") or p.get("url_c")
                if not url:
                    continue
                fn = out_dir / cls / f"flk_{p['id']}.jpg"
                if not (fn.exists() or save_image(url, fn, max_side)):
                    continue
                day = (p.get("datetaken") or "")[:10]
                rows.append({"file": f"{cls}/{fn.name}", "brand_query": cls, "source": "flickr", "src_id": p["id"],
                             "page_url": f"https://www.flickr.com/photos/{p['owner']}/{p['id']}",
                             "lat": lat, "lon": lon, "captured_at": day, "author": p.get("ownername", ""),
                             "license": FLICKR_LIC.get(str(p.get("license")), str(p.get("license"))), "license_url": "",
                             # cùng người chụp + cùng ngày = một nhóm cảnh (bảo thủ)
                             "group_id": f"flk_{p['owner']}_{day}"})
            if page >= int(ph.get("pages", 1) or 1):
                break
            time.sleep(0.5)
    log(f"[{cls}] Flickr: {sum(1 for r in rows if r['brand_query'] == cls and r['source'] == 'flickr')} ảnh")


# ---------------- (C) Wikimedia Commons ----------------
def commons_for_brand(cls, terms, out_dir, rows, limit=100, max_side=2048):
    n0 = len(rows)
    for term in terms:
        js = get_json("https://commons.wikimedia.org/w/api.php", {
            "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
            "gsrsearch": f"{term} filetype:bitmap", "gsrlimit": limit,
            "prop": "imageinfo|coordinates", "iiprop": "url|extmetadata|size", "iiurlwidth": max_side})
        for pg in (js.get("query") or {}).get("pages", {}).values():
            co = (pg.get("coordinates") or [{}])[0]
            lat, lon = co.get("lat"), co.get("lon")
            ii = (pg.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata", {})
            val = lambda k: re.sub("<[^>]+>", "", (em.get(k) or {}).get("value", "")).strip()
            cats = val("Categories")
            vn_ok = in_vn(lat, lon) or re.search(r"Viet ?nam|Hanoi|Ha Noi|Ho Chi Minh|Saigon|Da Nang|Hue|Hai Phong|Nha Trang", cats + pg.get("title", ""), re.I)
            if not vn_ok:
                continue
            url = ii.get("thumburl") or ii.get("url")
            if not url:
                continue
            pid = str(pg.get("pageid"))
            fn = out_dir / cls / f"wmc_{pid}.jpg"
            if not (fn.exists() or save_image(url, fn, max_side)):
                continue
            day = val("DateTimeOriginal")[:10]
            author = val("Artist")[:80]
            rows.append({"file": f"{cls}/{fn.name}", "brand_query": cls, "source": "commons", "src_id": pid,
                         "page_url": ii.get("descriptionurl", ""), "lat": lat or "", "lon": lon or "",
                         "captured_at": day, "author": author, "license": val("LicenseShortName"),
                         "license_url": val("LicenseUrl"), "group_id": f"wmc_{author}_{day}",
                         "note": "" if in_vn(lat, lon) else "không có tọa độ - kiểm tra bối cảnh VN"})
        time.sleep(0.5)
    log(f"[{cls}] Commons: {len(rows) - n0} ảnh")


# ---------------- trùng lặp + bảng kê ----------------
def dedup(rows, out_dir, thr=6):
    import imagehash
    hs = []
    for r in rows:
        try:
            h = imagehash.phash(Image.open(out_dir / r["file"]))
        except Exception:
            h = None
        r["phash"] = str(h) if h is not None else ""
        r["dup_of"] = ""
        for f2, h2 in hs:
            if h is not None and h - h2 <= thr:
                r["dup_of"] = f2; break
        if h is not None and not r["dup_of"]:
            hs.append((r["file"], h))
    return rows


COLS = ["file", "brand_query", "source", "src_id", "page_url", "lat", "lon", "captured_at", "author", "license",
        "license_url", "group_id", "poi_osm_id", "poi_name", "dist_m", "angle_diff", "phash", "dup_of",
        "keep", "location_note", "note"]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


def contact_sheets(rows, out_dir, sheet_dir, cols=5, cell=360):
    from PIL import ImageDraw
    sheet_dir.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in rows:
        if not r.get("dup_of"):
            by.setdefault(r["brand_query"], []).append(r)
    for cls, rs in by.items():
        for s in range(0, len(rs), cols * 4):
            chunk = rs[s:s + cols * 4]
            H = ((len(chunk) + cols - 1) // cols) * (cell + 22)
            sheet = Image.new("RGB", (cols * cell, H), "white"); d = ImageDraw.Draw(sheet)
            for k, r in enumerate(chunk):
                im = Image.open(out_dir / r["file"]); im.thumbnail((cell - 6, cell - 6))
                x, y = (k % cols) * cell, (k // cols) * (cell + 22)
                sheet.paste(im, (x + 3, y + 3)); d.text((x + 4, y + cell), Path(r["file"]).name, fill="black")
            sheet.save(sheet_dir / f"{cls}_{s // (cols * 4) + 1:02d}.jpg", quality=85)
