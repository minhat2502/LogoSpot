import json, copy, contextlib, io, sys
from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval
S = '/mnt/user-data/uploads/Đồ án/training/logospot_v6/subset/_so_sanh/'
V = json.load(open('/tmp/claude-0/-home-claude/20fd81d6-c545-5967-b1f7-844a4f68c23e/scratchpad/rq4eval/data/annotations/instances_val.json', encoding='utf8'))
man = json.load(open('/tmp/claude-0/-home-claude/20fd81d6-c545-5967-b1f7-844a4f68c23e/scratchpad/rq4eval/data/manifest.json', encoding='utf8'))
qt_files = {m['image'].split('/')[-1] for m in man if m['split'] == 'val' and m['source'] == 'FlickrLogos47'}
imgs = [i for i in V['images'] if i['file_name'] in qt_files]; ids = {i['id'] for i in imgs}
GT = {**V, 'images': imgs, 'annotations': [a for a in V['annotations'] if a['image_id'] in ids and a['category_id'] <= 32],
      'categories': [c for c in V['categories'] if c['id'] <= 32]}
fn2id = {i['file_name']: i['id'] for i in imgs}
print('QT val:', len(imgs), 'ảnh', len(GT['annotations']), 'hộp')
def ev(dets, gt=GT):
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = copy.deepcopy(gt); G.createIndex(); E = COCOeval(G, G.loadRes(dets), 'bbox'); E.evaluate(); E.accumulate(); E.summarize()
    return dict(AP=E.stats[0], AP50=E.stats[1], APs=E.stats[3], APm=E.stats[4], APl=E.stats[5])
R = {}
for m in ['yolo26s', 'yolo11s', 'rtdetr-l']:
    d = json.load(open(S + f'gop_{m}__coco_detections_val.json'))
    d = [x for x in d if x['image_id'] in ids and x['category_id'] <= 32]
    R[('gộp 52 lớp', m)] = ev(d)
sub_gt = json.load(open(S + 'qt_yolo26s__coco_gt_val.json'))
sid2fn = {i['id']: i['file_name'] for i in sub_gt['images']}
for m in ['yolo26s', 'yolo11s', 'rtdetr-l', 'rfdetr-s']:
    d = json.load(open(S + f'qt_{m}__coco_detections_val.json'))
    own = ev(d, sub_gt)  # đối chiếu số tự báo cáo
    d2 = [{**x, 'image_id': fn2id[sid2fn[x['image_id']]]} for x in d]
    R[('riêng QT', m)] = ev(d2)
    mv = json.load(open(S + f'qt_{m}__metrics_val.json')); rep = (mv.get('coco') or mv)['all']['AP']
    print(m, 'tự báo cáo AP', round(rep, 4), '| chấm lại trên GT của họ', round(own['AP'], 4), '| trên GT v6', round(R[('riêng QT', m)]['AP'], 4))
print()
for k, v in R.items(): print(f'{k[0]:12} {k[1]:9}', {a: round(b, 3) for a, b in v.items()})
