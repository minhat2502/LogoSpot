"""Write README, CHANGELOG, validation.json, SHA256SUMS.txt, DATASET_LOCK_V6.json for v6."""
import json,os,hashlib,collections
ROOT=os.environ.get('LOGOSPOT_ROOT',os.path.expanduser('~/mnt/Đồ án'))
NAME='DATA_LOGOSPOT_52_20261102_v6_OFFLINE';OUT=ROOT+'/'+NAME;V5=ROOT+'/DATA_LOGOSPOT_52_20261030_v5_OFFLINE'
def rj(p): return json.load(open(p,encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()
S=rj(OUT+'/summary.json');V=rj(OUT+'/validation_checks.json');man=rj(OUT+'/manifest.json');ex=rj(OUT+'/excluded.json');lin=rj(OUT+'/lineage_vn20_relabel.json')
v5s=rj(V5+'/summary.json')
validation={'status':'PASS_FORMAT_GEOMETRY_SPLIT' if V['status']=='PASS' else 'FAIL','images':S['images'],'boxes':S['boxes'],
 'yolo_coco_boxes_checked':V['boxes_checked'],'max_yolo_coco_error_pixels':V['max_yolo_coco_error_px'],
 'unaffected_images_byte_identical_to_v5':V['unaffected_identical_to_v5'],'relabeled_or_augmented_child_images':V['relabeled_or_child'],
 'augmented_children_recomputed_from_parent_max_error_px':V['aug_max_error_px'],'cross_split_group_overlap':len(V['groups_cross_split']),
 'split_changed_vs_v5':len(V['split_changed']),'orphan_or_missing_files':V['orphan_count']+len(V['missing_files']),
 'boxes_dropped_by_crop':len(V['dropped_outside_crop']),'official_ultralytics_parser':'NOT_RUN (ultralytics chưa cài trên máy kiểm tra)',
 'visual_review':'qa/v6_overlay_samples.jpg (14 ảnh: 3 crop mới, crop áp lại, box xoay, cặp cha–con tăng cường) + rà soát VN20_KIEM_TRA_CLAUDE_20261102; lấy mẫu, không phải toàn bộ'}
json.dump(validation,open(OUT+'/validation.json','w',encoding='utf8'),ensure_ascii=False,indent=2)
r=S['vn20_relabel'];exc=collections.Counter(e['reason'] for e in ex)
cl=f"""# CHANGELOG — {NAME}

Ngày 02/11/2026. Dựa trên DATA_LOGOSPOT_52_20261030_v5_OFFLINE (không sửa v5).

## Thay đổi
- Gán lại nhãn {r['relabeled_images']} ảnh VN20 thuộc gói 3 người (840 ảnh; agribank, bidv, mbbank, sabeco, techcombank, vietcombank, vietinbank, vinfast, vnpt, vpbank) theo quy tắc tách symbol/wordmark cùng class. Box trên các ảnh này: {r['boxes_v5_on_relabeled']} → {r['boxes_v6_on_relabeled']}.
- Nguồn nhãn: Người 01 và Người 02 lấy từ database Label Studio mới nhất (Người 02 gồm bổ sung lúc 13:20–13:24 ngày 02/11); Người 03 từ NGUOI_03_ket_qua.json. Chỉ dùng annotation đã Submit, không dùng prediction.
- Box xoay: tính 4 góc theo rotation rồi lấy hộp ngang bao ngoài.
- Crop: áp lại đúng vùng crop của v5 (crop_log) cho ảnh đã crop; mọi box mới nằm trong vùng crop. Crop mới (tọa độ ảnh gốc): vn20_p18_t3715 [0,90,994,920], vn20_p18_t3856 [0,133,1992,1165] — bỏ chữ chèn còn sót; vn20_p13_t2342 [0,0,633,300] — bỏ watermark "NGÂN…".
- Xóa box được người dùng đồng ý: vn20_p13_t2380 (1 box lạc), vn20_p13_t2542 (6 wordmark cao 4 px), vn20_p17_t3361 (4 box mờ trên tờ rơi). vn20_p4_t24: box lạc đã được xóa trong Label Studio.
- Loại khỏi bộ: {exc.get('USER_DELETED_DUPLICATE',0)} ảnh người dùng xóa vì trùng; {exc.get('PENDING_UNLABELED',0)} ảnh chưa gán (vn20_p13_t2347, val) — tạm loại; {exc.get('PARENT_EXCLUDED',0)} ảnh tăng cường có ảnh cha bị loại. Chi tiết: excluded.json.
- Ảnh tăng cường offline: giữ ảnh v5, tính lại nhãn con từ nhãn cha mới bằng (sx, sy, tx, ty) đã lưu. Không lập lại kế hoạch cân bằng.
- Phạm vi lớp: VCBR thuộc vietcombank; Bia Sài Gòn thuộc sabeco.

## Số liệu
| | v5 | v6 |
|---|---|---|
| Ảnh | {v5s['images']} | {S['images']} |
| Box | {v5s['boxes']} | {S['boxes']} |
| Train ảnh/box | {v5s['splits']['train']['images']}/{v5s['splits']['train']['boxes']} | {S['splits']['train']['images']}/{S['splits']['train']['boxes']} |
| Val ảnh/box | {v5s['splits']['val']['images']}/{v5s['splits']['val']['boxes']} | {S['splits']['val']['images']}/{S['splits']['val']['boxes']} |
| Test ảnh/box | {v5s['splits']['test']['images']}/{v5s['splits']['test']['boxes']} | {S['splits']['test']['images']}/{S['splits']['test']['boxes']} |
| Ảnh âm | {v5s['negative_images']} | {S['negative_images']} |

## Giới hạn
- Ảnh âm {v5s['negative_images']} → {S['negative_images']}: 9 ảnh nhãn rỗng nằm trong số ảnh người dùng xóa; 5 ảnh rỗng (3 ở test: vn20_p13_t2506, t2528, t2550; 2 ở train) nay có logo sau khi gán lại. Test chỉ còn {sum(1 for m in man if m['split']=='test' and m['negative'])} ảnh âm, nên chỉ số báo động giả trên ảnh không logo không đủ tin cậy nếu chỉ dùng tập này.
- 10 thương hiệu VN còn lại (acb, fpt, mobifone, viettel, bitis, canifa, vinamilk, thtruemilk, yody, owen) chưa qua lượt tách symbol/text; trong bộ có thể còn hộp trọn logo của các lớp này.
- 7 ảnh VN có pixel khác nhẹ giữa ảnh gói sửa và ảnh v5 (cùng kích thước, do sửa JPEG/nền trong suốt ở v3); dùng ảnh v5, tọa độ không đổi.
- Chưa chạy parser Ultralytics chính thức; kiểm tra trực quan là lấy mẫu.
"""
open(OUT+'/CHANGELOG.md','w',encoding='utf8').write(cl)
readme=f"""# LogoSpot 52 v6 — VN20 tách symbol/text

Kế thừa v5 (split, nhóm cảnh, seed 42, ảnh tăng cường offline). Thay nhãn 10 thương hiệu VN trong gói sửa: symbol và wordmark tách rời là hai box cùng class. Xem CHANGELOG.md, summary.json, lineage_vn20_relabel.csv, excluded.json.

{S['images']} ảnh, {S['boxes']} box, 52 lớp. YOLO ID 0–51 (labels/), COCO 1–52 (annotations/instances_{{train,val,test}}.json). Sau khi chuyển máy: python configure_dataset.py --output data.yaml.

Val/test không tăng cường. Ảnh tăng cường không phải cảnh độc lập. Kiểm tra: validation.json, validation_checks.json, qa/.
"""
open(OUT+'/README.md','w',encoding='utf8').write(readme)
# SHA256SUMS: data files from manifest hashes (verified), metadata hashed now
lines=[]
for m in man: lines.append((m['image'],m['export_sha256']));lines.append((m['label'],m['label_sha256']))
for root,_,files in os.walk(OUT):
    for f in files:
        rel=os.path.relpath(os.path.join(root,f),OUT).replace('\\','/')
        if rel.startswith(('images/','labels/')) or rel=='SHA256SUMS.txt' or rel=='DATASET_LOCK_V6.json': continue
        lines.append((rel,sha(os.path.join(root,f))))
open(OUT+'/SHA256SUMS.txt','w',encoding='utf8').write(''.join(f'{h}  {p}\n' for p,h in sorted(lines)))
def digest(s): return hashlib.sha256(json.dumps(sorted([m['key'],m['export_sha256'],m['label_sha256']] for m in man if m['split']==s),separators=(',',':'),ensure_ascii=False).encode('utf8')).hexdigest()
lock={'protocol':'LogoSpot_protocol_v2','status':'DATA_LOCKED_TRAIN_RECIPES_PENDING_PILOT','dataset_version':NAME,'supersedes':'DATA_LOGOSPOT_52_20261030_v5_OFFLINE',
 'dataset_zip_sha256':None,'zip_note':'Chưa tạo zip; hash theo SHA256SUMS.txt',
 'seed_split':42,'seed_offline':42,'train_files':S['splits']['train']['images'],'offline_files':S['offline_images'],'val_files':S['splits']['val']['images'],'test_files':S['splits']['test']['images'],'classes':52,
 'hashes':{n:sha(OUT+'/'+n) for n in ['manifest.json','groups.json','class_mapping.json','augmentation_config.json','augmentation_transforms.json','SHA256SUMS.txt']},
 'split_content_digests':{s:digest(s) for s in ['train','val','test']},'digest_convention':'SHA256 of UTF-8 compact JSON sorted tuples [key,image_sha256,label_sha256]',
 'semantic_release_gate':'v6 format/geometry PASS; 10 thương hiệu VN trong gói sửa đã tách symbol/text; 10 thương hiệu VN còn lại và FlickrLogos giữ chính sách cũ; vn20_p13_t2347 tạm loại.'}
json.dump(lock,open(OUT+'/DATASET_LOCK_V6.json','w',encoding='utf8'),ensure_ascii=False,indent=2)
print(json.dumps(lock,ensure_ascii=False,indent=1));print(validation['status'])
