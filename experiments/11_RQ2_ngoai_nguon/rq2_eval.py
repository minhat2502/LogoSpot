# Đánh giá RQ2: cùng checkpoint, cùng evaluator (pycocotools) trên giao các lớp.
# Dùng chung cho (1) test FlickrLogos cắt theo lớp và (2) tập ngoài nguồn tại Việt Nam.
import contextlib, copy, io, json
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def make_coco(gt_dict):
    with _quiet():
        c = COCO()
        c.dataset = copy.deepcopy(gt_dict)
        c.createIndex()
    return c


def select(gt, dets, cat_names, source=None):
    """Giữ ảnh (theo nguồn nếu có) chứa >= 1 hộp thuộc cat_names; GT và dự đoán chỉ giữ các lớp đó."""
    name2id = {c["name"]: c["id"] for c in gt["categories"]}
    cids = {name2id[n] for n in cat_names}
    imgs = [i for i in gt["images"] if source is None or i.get("source") == source]
    keep = {a["image_id"] for a in gt["annotations"] if a["category_id"] in cids}
    imgs = [i for i in imgs if i["id"] in keep]
    ids = {i["id"] for i in imgs}
    g = {"images": imgs, "categories": gt["categories"],
         "annotations": [a for a in gt["annotations"] if a["image_id"] in ids and a["category_id"] in cids]}
    d = [p for p in dets if p["image_id"] in ids and p["category_id"] in cids]
    return g, d, sorted(cids)


def recall_at(g, d, cids, thr, iou=0.5):
    """Recall trung bình theo lớp tại ngưỡng tin cậy thr, ghép một-một cùng lớp, IoU >= iou."""
    def xyxy(b):
        return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]])
    per = {}
    for c in cids:
        G = {}
        for a in g["annotations"]:
            if a["category_id"] == c and not a.get("iscrowd", 0):
                G.setdefault(a["image_id"], []).append(xyxy(a["bbox"]))
        n = sum(len(v) for v in G.values())
        if n == 0:
            continue
        tp = 0
        P = sorted([p for p in d if p["category_id"] == c and p["score"] >= thr], key=lambda p: -p["score"])
        used = {k: np.zeros(len(v), bool) for k, v in G.items()}
        for p in P:
            if p["image_id"] not in G:
                continue
            B = np.stack(G[p["image_id"]]); b = xyxy(p["bbox"])
            iw = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
            ih = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
            inter = iw * ih
            u = (b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
            o = inter / u.clip(1e-9); o[used[p["image_id"]]] = -1
            j = int(o.argmax())
            if o[j] >= iou:
                used[p["image_id"]][j] = True; tp += 1
        per[c] = tp / n
    return float(np.mean(list(per.values()))) if per else float("nan"), per


def coco_metrics(g, d, cids):
    cg = make_coco(g)
    with _quiet():
        cd = cg.loadRes(copy.deepcopy(d)) if d else None
        if cd is None:
            return {"AP": 0.0, "AP50": 0.0, "APs": float("nan"), "per_class": {}}
        E = COCOeval(cg, cd, "bbox"); E.params.catIds = cids; E.params.imgIds = [i["id"] for i in g["images"]]
        E.evaluate(); E.accumulate(); E.summarize()
    pr = E.eval["precision"]  # T,R,K,A,M
    per = {}
    for k, c in enumerate(E.params.catIds):
        x = pr[:, :, k, 0, -1]; x = x[x > -1]
        per[c] = float(x.mean()) if x.size else float("nan")
    s = E.stats
    return {"AP": float(s[0]), "AP50": float(s[1]), "APs": float(s[3]) if s[3] > -1 else float("nan"),
            "per_class": per}


def summary(g, d, cids, thr):
    m = coco_metrics(g, d, cids)
    r, rper = recall_at(g, d, cids, thr)
    small = sum(1 for a in g["annotations"] if a["area"] < 32 ** 2)
    return {"n_img": len(g["images"]), "n_box": len(g["annotations"]), "n_small": small,
            "n_cls": len({a["category_id"] for a in g["annotations"]}),
            "n_group": len({i.get("group_id", i["id"]) for i in g["images"]}),
            "AP": m["AP"], "AP50": m["AP50"], "APs": m["APs"], "Recall": r,
            "per_class_AP": m["per_class"], "per_class_R": rper}


def bootstrap(g, d, cids, thr, n=1000, seed=0):
    """Bootstrap theo group_id (mỗi nhóm cảnh là một đơn vị lấy mẫu)."""
    rng = np.random.default_rng(seed)
    grp = {}
    for i in g["images"]:
        grp.setdefault(i.get("group_id", i["id"]), []).append(i)
    keys = list(grp)
    A = {}
    for a in g["annotations"]:
        A.setdefault(a["image_id"], []).append(a)
    D = {}
    for p in d:
        D.setdefault(p["image_id"], []).append(p)
    out = {"AP": [], "AP50": [], "APs": [], "Recall": []}
    for _ in range(n):
        imgs, anns, dets, nid, aid = [], [], [], 0, 0
        for k in rng.choice(len(keys), len(keys), replace=True):
            for im in grp[keys[k]]:
                nid += 1
                imgs.append({**im, "id": nid})
                for a in A.get(im["id"], []):
                    aid += 1; anns.append({**a, "id": aid, "image_id": nid})
                for p in D.get(im["id"], []):
                    dets.append({k2: v for k2, v in p.items() if k2 not in ("id", "segmentation", "area")} | {"image_id": nid})
        gb = {"images": imgs, "annotations": anns, "categories": g["categories"]}
        m = coco_metrics(gb, dets, cids); r, _ = recall_at(gb, dets, cids, thr)
        for key, v in (("AP", m["AP"]), ("AP50", m["AP50"]), ("APs", m["APs"]), ("Recall", r)):
            out[key].append(v)
    ci = {}
    for key, v in out.items():
        v = np.array(v, float); v = v[~np.isnan(v)]
        ci[key] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v.size else None
    return ci
