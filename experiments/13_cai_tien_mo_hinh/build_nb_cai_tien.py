"""Sinh notebook Kaggle cho các thí nghiệm cải tiến sau E7 (thư mục 13_cai_tien_mo_hinh).

Lấy notebook E7 chính thức trên v6.1 (08_v6_1_E6_E7_test_SAHI/notebook/LogoSpot_v6_1_yolo26s_1280_e7_seed42.ipynb)
làm khuôn, giữ nguyên toàn bộ phần dữ liệu, kiểm hash, huấn luyện, đánh giá; chỉ chèn thêm:
  - ô ghi logospot_cai_tien.py và cài bản vá (trước khi import ultralytics);
  - vài dòng tham số CT_EXP ở cuối ô tham số;
  - ô dựng checkpoint khởi tạo (K3, K4) hoặc cắt ô 640 px (E8c) ngay trước khi train;
  - ô đánh giá một lượt + SAHI-lọc bằng pycocotools trên validation (và E7 cùng seed nếu có Input LOGOSPOT_E7_BEST).
Test KHÔNG được mở (EVAL_TEST bị khóa False).

Chạy:  python build_nb_cai_tien.py   (từ thư mục 13_cai_tien_mo_hinh)
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent / "08_v6_1_E6_E7_test_SAHI/notebook/LogoSpot_v6_1_yolo26s_1280_e7_seed42.ipynb"
MODULE = HERE / "logospot_cai_tien.py"
OUT = HERE / "notebook" / "_ban_goc_tu_builder"   # bản sinh tự động; chỉ notebook cần chạy mới được chép ra notebook/

EXPS = {
    "K3_p2side": "Thêm đầu dò P2/4 dạng nhánh phụ (tầng 0–22 và đầu P3–P5 nạp đủ trọng số COCO; STAL giữ stride_val 16)",
    "K4_ca2": "Coordinate Attention trên P3/P4/P5 với γ khởi tạo 0,1 và không weight decay (sửa lỗi K2)",
    "E8a_nwdassign": "NWD trong gán nhãn TAL: độ khớp = 0,5·CIoU + 0,5·NWD (C = 32 px), cả O2M và O2O",
    "E8b_scale09": "Tăng biên độ phóng/thu khi tăng cường: scale 0,7 → 0,9",
    "E7ref_b8": "Đối chứng cho K3: E7 nguyên bản nhưng batch 8 (K3 hết bộ nhớ GPU ở batch 16)",
    "K5_p2ft": "Gắn nhánh P2 vào E7 đã huấn luyện (mọi tầng và đầu P3–P5 lấy từ E7, chỉ nhánh P2 mới) rồi huấn luyện tiếp 30 epoch, lr0 0,002, batch 8",
    "E7ft_ref": "Đối chứng cho K5: E7 huấn luyện tiếp 30 epoch cùng công thức với K5 nhưng KHÔNG có P2",
    "E8c_tile": "Thêm ô 640 px có logo nhỏ cắt từ ảnh train (lưới SAHI-lọc, phóng ×2 khi train 1280 px)",
    "E8d_yolo26m": "YOLO26m thay YOLO26s (batch 8, nbs 64)",
    "E8e_kd": "Chưng cất tri thức từ YOLO26m của E8d sang YOLO26s (distill_model có sẵn trong Ultralytics 8.4.174, dis 6,0); chạy SAU E8d",
    "K6_dys": "DySample (ICCV 2023) thay 2 tầng phóng nearest trong neck (tầng 11, 14); mọi tầng khác nạp đủ trọng số COCO",
    "K7_spd": "SPD-P2→P3: space-to-depth đặc trưng P2/4 của backbone, chiếu 1×1 rồi cộng vào P3/8 của neck (BN zero-init); không thêm đầu dò P2",
}
SEEDS = [42, 2026]
# Giai đoạn 2 (hoãn đến khi có kết quả giai đoạn 1): mô hình lớn và chưng cất
PHASE2 = {"E8d_yolo26m", "E8e_kd"}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}

def src(cell):
    return "".join(cell["source"])

def replace_once(cell, old, new):
    s = src(cell)
    assert s.count(old) == 1, (old, s.count(old))
    cell["source"] = s.replace(old, new)

RULE = """**Quy tắc nhận (ghi trước khi chạy, xem `QUY_TAC_NHAN_CAI_TIEN.json`):** so với **E7 cùng seed trên validation v6.1**,
trung bình hai seed (42, 2026): mAP@0.5:0.95 (Ultralytics) tăng ≥ 0,005, nhóm Việt Nam không giảm, không seed nào thấp hơn E7.
Chỉ số phụ: AP SAHI-lọc (pycocotools, cùng notebook). Cấu hình đạt phải chạy thêm seed 7 trước khi dùng. **Không mở test.**"""

INSTALL_CELL = """import sys, os
sys.path.insert(0, '/kaggle/working')
import logospot_cai_tien as LC
print('Vá TAL:', LC.install_tal_patch())
print('Cài CoordAtt2:', LC.install_coordatt2())
print('Cài DySample/SPDInject:', LC.install_kientruc2())
# Ultralytics phải được import SAU ô này. Nếu đã import trước đó: Restart Session rồi Run All.
"""

def params_tail(exp):
    return f"""

# ---- Cải tiến sau E7 (13_cai_tien_mo_hinh): đúng MỘT thay đổi so với E7 ----
CT_EXP = '{exp}'
assert not EVAL_TEST, 'Thí nghiệm cải tiến không được mở test'
CT_INFO = {{'exp': CT_EXP, 'mo_ta': {EXPS[exp]!r}}}
os.environ['LOGOSPOT_NWD_ASSIGN'] = '1' if CT_EXP == 'E8a_nwdassign' else '0'
os.environ.update(LOGOSPOT_NWD_ASSIGN_W='0.5', LOGOSPOT_NWD_ASSIGN_C='32')
os.environ['LOGOSPOT_STAL_VAL'] = '16' if CT_EXP in ('K3_p2side', 'K5_p2ft') else ''   # P2 làm stride[1] = 8; giữ 16 như mô hình gốc
if CT_EXP == 'E8b_scale09':
    HYP['scale'] = SCALE = 0.9
    EXTRA = {{**EXTRA, 'scale': 0.9}}
if CT_EXP in ('K5_p2ft', 'E7ft_ref'):   # huấn luyện tiếp từ E7: cùng công thức cho cả hai nhánh
    HYP.update(epochs=30, lr0=0.002, warmup_epochs=1.0)
    EPOCHS = 30
    EXTRA = {{**EXTRA, 'epochs': 30, 'lr0': 0.002, 'warmup_epochs': 1.0}}
if CT_EXP == 'E8d_yolo26m':
    MODEL_WEIGHT = 'yolo26m.pt'
    HYP['batch'] = BATCH = 8       # YOLO26m @1280 trên 2×T4; nbs 64 giữ batch hiệu dụng 64
CT_BATCH = 8 if CT_EXP in ('K3_p2side', 'E7ref_b8', 'K5_p2ft', 'E7ft_ref') else None   # K3 hết bộ nhớ ở batch 16 (2×T4); E7ref_b8 là đối chứng cùng batch
if CT_BATCH:
    HYP['batch'] = BATCH = CT_BATCH
CT_INFO.update(env={{k: os.environ.get(k) for k in ('LOGOSPOT_NWD_ASSIGN', 'LOGOSPOT_STAL_VAL')}}, hyp_changes={{k: HYP[k] for k in ('scale', 'batch')}},
               model_weight=MODEL_WEIGHT)
VARIANT = VARIANT + '_' + CT_EXP
print('CT_EXP =', CT_EXP, '| VARIANT =', VARIANT, '| batch', BATCH, '| scale', SCALE)
"""

CHECK_CELL = """from ultralytics.utils.tal import TaskAlignedAssigner
assert getattr(TaskAlignedAssigner.iou_calculation, '_logospot', False), 'Chưa vá TAL: Restart Session rồi Run All'
import ultralytics.nn.tasks as _T
assert hasattr(_T, 'DySample') and hasattr(_T, 'SPDInject'), 'Chưa cài DySample/SPDInject: Restart Session rồi Run All'
print('Vá TAL OK | NWD trong gán nhãn:', os.environ.get('LOGOSPOT_NWD_ASSIGN'), '| STAL stride_val:', os.environ.get('LOGOSPOT_STAL_VAL') or 'mặc định')
"""

PREP_CELL = """# ---- Cải tiến: chuẩn bị mô hình khởi tạo / dữ liệu ô (chạy TRƯỚC khi train) ----
if CT_EXP in ('K3_p2side', 'K4_ca2', 'K6_dys', 'K7_spd'):
    variant = {'K3_p2side': 'p2side', 'K4_ca2': 'ca2', 'K6_dys': 'dys', 'K7_spd': 'spd'}[CT_EXP]
    init_ckpt, init_report = LC.build_init_checkpoint(variant, RUN_DIR/'init', NAMES, coco_weights='yolo26s.pt')
    print(init_report)
    CT_INFO['init'] = init_report
    MODEL_WEIGHT = str(init_ckpt)
if CT_EXP in ('K5_p2ft', 'E7ft_ref'):
    e7 = sorted(Path('/kaggle/input').rglob(f'e7_seed{SEED}_best.pt'))
    assert e7, f'Cần Input LOGOSPOT_E7_BEST chứa e7_seed{SEED}_best.pt'
    CT_INFO['e7_nguon'] = {'path': str(e7[0]), 'sha256': sha(e7[0])}
    if CT_EXP == 'E7ft_ref':
        MODEL_WEIGHT = str(e7[0])
    else:
        init_ckpt, init_report = LC.build_init_checkpoint('p2side', RUN_DIR/'init', NAMES, coco_weights=str(e7[0]))
        print(init_report)
        CT_INFO['init'] = init_report
        MODEL_WEIGHT = str(init_ckpt)
if CT_EXP == 'E8c_tile':
    aug_names = {Path(m['image']).name for m in manifest if m['split'] == 'train' and (m.get('augmentation') or m.get('parent_key'))}
    TILE_DIR = RUN_DIR/'tiles'
    tile_stats = LC.make_tiles(VIEW/'images'/'train', VIEW/'labels'/'train', aug_names, TILE_DIR/'images', TILE_DIR/'labels',
                               tile=640, overlap=0.25, small_px=64, keep_frac=0.6, amb_lo=0.25, max_tiles=4)
    if MODE == 'smoke':
        print('smoke: chỉ thử cắt ô', tile_stats)
    for p in sorted((TILE_DIR/'images').iterdir()):
        (VIEW/'images'/'train'/p.name).symlink_to(p)
        (VIEW/'labels'/'train'/(p.stem + '.txt')).symlink_to(TILE_DIR/'labels'/(p.stem + '.txt'))
    tile_stats['offline_skipped'] = len(aug_names)
    (RUN_DIR/'tiles_stats.json').write_text(json.dumps(tile_stats, indent=2))
    CT_INFO['tiles'] = tile_stats
    print('Ô 640 px thêm vào train:', tile_stats, '| ảnh train sau khi thêm:', len(list((VIEW/'images'/'train').iterdir())))
if CT_EXP == 'E8e_kd':
    teachers = sorted(Path('/kaggle/input').rglob(f'teacher_yolo26m_seed{SEED}.pt'))
    assert teachers, f'Cần Input chứa teacher_yolo26m_seed{SEED}.pt (đổi tên từ fit/weights/best.pt của E8d_yolo26m cùng seed)'
    HYP['distill_model'] = str(teachers[0])
    CT_INFO['teacher'] = {'path': str(teachers[0]), 'sha256': sha(teachers[0])}
    print('Giáo viên:', CT_INFO['teacher'])
CT_INFO['model_weight'] = MODEL_WEIGHT
print('MODEL_WEIGHT =', MODEL_WEIGHT)
"""

SAHI_CELL = """# ---- Một lượt và SAHI-lọc trên validation (pycocotools; giống prototype/logospot_core.py, cấu hình S1280_nms_f64) ----
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
GT_VAL = DATA_ROOT/'annotations/instances_val.json'
if MODE == 'smoke':
    _g = json.loads(GT_VAL.read_text(encoding='utf8')); _keep = {Path(m['image']).name for m in selected['val']}
    _g['images'] = [i for i in _g['images'] if i['file_name'] in _keep]; _ids = {i['id'] for i in _g['images']}
    _g['annotations'] = [a for a in _g['annotations'] if a['image_id'] in _ids]
    GT_VAL = RUN_DIR/'gt_val_smoke.json'; GT_VAL.write_text(json.dumps(_g))
dev0 = 0 if N_GPU else 'cpu'
t = time.perf_counter()
SAHI_RES = {'model': LC.eval_val(best, GT_VAL, VIEW/'images'/'val', dev0)[0]}
SAHI_RES['seconds'] = time.perf_counter() - t
ref = sorted(Path('/kaggle/input').rglob(f'e7_seed{SEED}_best.pt'))
if ref:
    SAHI_RES['E7_ref'] = LC.eval_val(YOLO(str(ref[0])), GT_VAL, VIEW/'images'/'val', dev0)[0]
    SAHI_RES['E7_ref_path'] = str(ref[0])
else:
    print(f'Không thấy e7_seed{SEED}_best.pt trong Input: chỉ có số của mô hình mới (so với E7 theo số đã lưu).')
try:   # K6/K7: nhánh mới có thực sự học không (offset DySample, γ của BN nhánh SPD)
    _mm = best.model.model
    if CT_EXP == 'K6_dys':
        SAHI_RES['nhanh_moi'] = {f'dysample_{i}_offset_abs_mean': float(_mm[i].offset.weight.abs().mean()) for i in (11, 14)}
    if CT_EXP == 'K7_spd':
        SAHI_RES['nhanh_moi'] = {'spd_bn_gamma_abs_mean': float(_mm[17].proj.bn.weight.abs().mean())}
    if 'nhanh_moi' in SAHI_RES: print('Nhánh mới:', SAHI_RES['nhanh_moi'])
except Exception as e:
    print('Không đọc được tham số nhánh mới:', e)
(RUN_DIR/'metrics_val_full_sahi.json').write_text(json.dumps(SAHI_RES, indent=2), encoding='utf8')
SAHI_ROW = {}
for who in ('model', 'E7_ref'):
    if who not in SAHI_RES: continue
    for mode in ('full', 'sahi'):
        r = SAHI_RES[who][mode]
        print(f"{who:6s} {mode:4s}  AP {r['all']['AP']:.4f}  AP50 {r['all']['AP50']:.4f}  APs {r['all']['APs']:.4f}  QT {r['quoc_te']['AP']:.4f}  VN {r['VN']['AP']:.4f}")
        tag = '' if who == 'model' else 'E7_'
        SAHI_ROW.update({f'{tag}coco_{mode}_AP': r['all']['AP'], f'{tag}coco_{mode}_APs': r['all']['APs'], f'{tag}coco_{mode}_VN': r['VN']['AP'], f'{tag}coco_{mode}_QT': r['quoc_te']['AP']})
if 'E7_ref' in SAHI_RES:
    for mode in ('full', 'sahi'):
        d = {k: SAHI_RES['model'][mode][g][m] - SAHI_RES['E7_ref'][mode][g][m] for k, g, m in (('ΔAP', 'all', 'AP'), ('ΔAPs', 'all', 'APs'), ('ΔVN', 'VN', 'AP'))}
        print(mode, {k: round(v, 4) for k, v in d.items()})
"""

def build(exp, seed, tmpl):
    nb = copy.deepcopy(tmpl)
    C = nb["cells"]
    assert src(C[3]).startswith("%%writefile /kaggle/working/logospot_nwd.py")
    assert "EXP = 'E5_combo'" in src(C[6]) and "SEED = 42" in src(C[6])
    assert src(C[13]).startswith("# ---- E7: thêm dữ liệu bổ sung vào TRAIN")
    assert src(C[14]).startswith("## 4. Huấn luyện")
    assert src(C[17]).startswith("best = MODEL_CLASS(str(BEST))")
    C[0] = md(f"# LogoSpot v6.1 — cải tiến sau E7: {exp} — seed {seed}\n\n"
              f"**Thay đổi duy nhất so với E7:** {EXPS[exp]}.\n\n"
              "Mọi phần còn lại giữ nguyên notebook E7 chính thức (`08_v6_1_E6_E7_test_SAHI/notebook/LogoSpot_v6_1_yolo26s_1280_e7_seed*.ipynb`): "
              "dữ liệu v6.1 + 493 ảnh bổ sung, YOLO26s 1280 px, SGD lr0 0,01, scale 0,7, loss NWD, 50 epoch.\n\n"
              "**Cách dùng:** Add Input dataset v6.1 đầy đủ `DATA_LOGOSPOT_52_20261109_v6_1_OFFLINE` (Kaggle: `data-logospot-52-20261109-v6-1-offline`, đã có sẵn `bo_sung_E7`) — "
              "chỉ khi KHÔNG có bộ này mới cần cách cũ (`DATA_LOGOSPOT_52_20261108_E7` + `DATA_LOGOSPOT_V6_1_OVERLAY`); thêm `LOGOSPOT_E7_BEST` "
              "(chứa `e7_seed42_best.pt`, `e7_seed2026_best.pt`) để đo E7 cùng pipeline → GPU T4×2 + Internet On → Save & Run All → tải `*_artifacts.zip`.\n\n" + RULE)
    replace_once(C[1], "ensure('pycocotools', 'pycocotools')", "ensure('pycocotools', 'pycocotools')\nensure('sahi', 'sahi==0.14.0')")
    replace_once(C[6], "SEED = 42  # E7 chính thức: notebook này chạy seed 42", f"SEED = {seed}")
    C[6]["source"] = src(C[6]) + params_tail(exp)
    replace_once(C[15], "'copy_paste': CP_INFO}", "'copy_paste': CP_INFO, 'cai_tien': CT_INFO}")
    replace_once(C[22], "pd.DataFrame([row]).to_csv(RUN_DIR/'summary_row.csv', index=False)",
                 "row.update(ct_exp=CT_EXP, **SAHI_ROW)\npd.DataFrame([row]).to_csv(RUN_DIR/'summary_row.csv', index=False)")
    module_cell = code("%%writefile /kaggle/working/logospot_cai_tien.py\n" + MODULE.read_text(encoding="utf8"))
    # chèn từ dưới lên để chỉ số phía trên không đổi
    C.insert(18, md("## 5b. Một lượt và SAHI-lọc (pycocotools) — mô hình mới và E7 cùng seed"))
    C.insert(19, code(SAHI_CELL))
    C.insert(14, code(PREP_CELL))
    C.insert(8, code(CHECK_CELL))
    C.insert(5, code(INSTALL_CELL))
    C.insert(5, module_cell)
    C.insert(5, md("## 0b. Cài bản vá cải tiến (TAL/NWD gán nhãn, CoordAtt2, DySample, SPDInject) — trước khi import ultralytics"))
    return nb

def main():
    tmpl = json.loads(TEMPLATE.read_text(encoding="utf8"))
    OUT.mkdir(exist_ok=True)
    made = []
    for exp in EXPS:
        for seed in SEEDS:
            nb = build(exp, seed, tmpl)
            d = OUT
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"LogoSpot_v6_1_{exp}_seed{seed}.ipynb"
            p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8")
            made.append(p.name)
    print("\n".join(made))

if __name__ == "__main__":
    main()
