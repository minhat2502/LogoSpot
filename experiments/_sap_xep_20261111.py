# Sắp xếp lại training\logospot_v6 theo thứ tự thí nghiệm trong báo cáo (11/11/2026). Chỉ di chuyển, không xóa.
import os, shutil, csv, glob
M=[]  # (cũ, mới)
def mv(src, dst_dir, new=None):
    if not os.path.exists(src): print('KHÔNG CÓ:', src); return
    os.makedirs(dst_dir, exist_ok=True); dst=os.path.join(dst_dir, new or os.path.basename(src))
    assert not os.path.exists(dst), dst
    shutil.move(src, dst); M.append((src, dst))
B='Base line/'
D1='01_baseline_640'; D2='02_do_phan_giai'; D3='03_tinh_chinh_E0-E5'; D4='04_kien_truc_K1_K2'; D5='05_E6_NWD'; D6='06_RQ4_giam_chat_luong'
D7='07_E7_bo_sung_du_lieu'; D8='08_v6_1_E6_E7_test_SAHI'; D9='09_gop_vs_train_rieng'; D10='10_YOLO11s_chuoi'; D99='99_khong_dung_trong_bao_cao'
# 01
for f in glob.glob('LogoSpot_v6_*_default_baseline.ipynb')+['LogoSpot_v6_rfdetr-s_evalonly_from_checkpoint.ipynb','create_v6_baselines.py','create_v6_rfdetr.py']: mv(f, D1+'/notebook')
for z in ['yolov8s','yolov9s','yolov10s','yolov11s','yolov26s','rtdetr-l','rf-detr-s']: mv(B+z+'.zip', D1+'/ket_qua')
mv(B+'_tong_hop', D1)
# 02
for z in ['yolo11s_1024','yolo11s_1280','yolo26s_1024','yolo26s_1280']: mv(B+z+'.zip', D2+'/ket_qua')
mv('V6_1_chinh_thuc/rt-detr-l_1024.zip', D2+'/ket_qua', 'rtdetr-l_1024.zip')
mv('RTDETR_1024/LogoSpot_v6_rtdetr-l_1024.ipynb', D2+'/notebook')
for f in glob.glob('RTDETR_1024/*_R[12]_*.ipynb'): mv(f, D2+'/notebook_chua_chay')
# 03
mv('LogoSpot_v6_yolo26s_1280_finetune.ipynb', D3+'/notebook')
for z in ['yolov26s_e1','yolov26s_e2','yolov26s_e2b','yolov26s_e3','yolov26s_e4']: mv(B+'finetune/'+z+'.zip', D3+'/ket_qua')
mv(B+'v26s_e5.zip', D3+'/ket_qua', 'yolo26s_E5_seed42.zip'); mv(B+'yolo26s_1280_E5_2026.zip', D3+'/ket_qua', 'yolo26s_E5_seed2026.zip'); mv(B+'yolo26s_1280_E0_2026.zip', D3+'/ket_qua', 'yolo26s_E0_seed2026.zip')
mv(B+'finetune/_phan_tich', D3)
# 04
mv('LogoSpot_v6_yolo26s_1280_arch.ipynb', D4+'/notebook'); mv('logospot_arch.py', D4+'/notebook')
mv(B+'finetune/yolo26s_A1_p2.zip', D4+'/ket_qua', 'yolo26s_K1_p2.zip'); mv(B+'finetune/yolo26s_A2_ca.zip', D4+'/ket_qua', 'yolo26s_K2_ca.zip')
# 05
mv('LogoSpot_v6_yolo26s_1280_e6_nwd.ipynb', D5+'/notebook')
for f in ['build_nb_nwd.py','logospot_nwd.py']: mv('e6/'+f, D5+'/notebook')
for f in glob.glob('e6/*.zip'): mv(f, D5+'/ket_qua')
# 06
for f in ['LogoSpot_v6_yolo26s_1280_e6_rq4_degrade.ipynb','LogoSpot_v6_yolo26s_1280_rq4_degrade.ipynb']: mv(f, D6+'/notebook')
for f in ['LogoSpot_v6_evalonly_from_bestpt.ipynb','build_nb.py','build_nb_e6.py','logospot_degrade.py']: mv('rq4/'+f, D6+'/notebook')
for f in glob.glob('rq4/*.zip'): mv(f, D6+'/ket_qua')
# 07
mv('copypaste aug', D7, 'cong_cu_copy_paste')
mv('LogoSpot_v6_yolo26s_1280_e7_cp.ipynb', D7+'/thu_so_bo_copy_paste')
for f in sorted(os.listdir('e7')): mv('e7/'+f, D7+'/thu_so_bo_copy_paste')
for f in sorted(os.listdir('E7_chinh_thuc')): mv('E7_chinh_thuc/'+f, D7+'/E7_tren_v6')
# 08
for f in sorted(os.listdir('V6_1_chinh_thuc')):
    p='V6_1_chinh_thuc/'+f
    if f=='SAHI': mv(p, D8)
    elif f.startswith('yolo26s_1280_e') and f.endswith('.zip'): mv(p, D8+'/ket_qua_val')
    elif f=='E7_v6_1_TEST_artifacts.zip': mv(p, D8+'/ket_qua_test')
    elif f=='V6_1_OVERLAY.zip' or f.startswith('0_TAO_DATA'): mv(p, D8+'/du_lieu_v6_1')
    else: mv(p, D8+'/notebook')
# 09
S='subset/'
for f in glob.glob(S+'LogoSpot_v6QT_*.ipynb')+glob.glob(S+'LogoSpot_v6VN_*.ipynb')+[S+'_subset_cell.py',S+'build_subset_nbs.py',S+'HUONG_DAN_CHAY.md']: mv(f, D9+'/notebook_cu_loc_tu_bo_gop')
for f in glob.glob(S+'flickr32/*.ipynb'): mv(f, D9+'/QT_flickr32/notebook')
for f in glob.glob(S+'1/*.zip')+glob.glob(S+'2/flickr32_Trainresults/*.zip'): mv(f, D9+'/QT_flickr32/ket_qua')
for f in glob.glob(S+'vn20/*.ipynb')+[S+'vn20/build_vn20_nbs.py',S+'vn20/HUONG_DAN_CHAY_VN20.md']: mv(f, D9+'/VN20/notebook')
for f in glob.glob(S+'vn20/*_2.zip'): mv(f, D9+'/VN20_doi_chung_lr/ket_qua', os.path.basename(f).replace('_640_baseline_2','_vn20v6_lrgop').replace('yolov11s','yolo11s'))
for f in glob.glob(S+'vn20/*.zip'): mv(f, D9+'/VN20/ket_qua', os.path.basename(f).replace('yolov11s_640','yolo11s_640'))
for f in glob.glob(S+'vn20/doi_chung_lr/*.ipynb'): mv(f, D9+'/VN20_doi_chung_lr/notebook')
mv(S+'_so_sanh', D9, 'so_sanh')
# 10
for f in sorted(os.listdir('YOLO11S_chuoi')): mv('YOLO11S_chuoi/'+f, D10+'/notebook')
os.makedirs(D10+'/ket_qua', exist_ok=True)
# 99
for f in glob.glob('LogoSpot_v6tiles_*.ipynb')+['build_v6_tiles.py','create_v6_tiles_notebook.py']: mv(f, D99+'/tiles640_SAHI_train')
# dọn thư mục rỗng
for d in ['Base line/finetune','Base line','e6','e7','rq4','E7_chinh_thuc','V6_1_chinh_thuc','RTDETR_1024','YOLO11S_chuoi','subset/1','subset/2/flickr32_Trainresults','subset/2','subset/flickr32','subset/vn20/doi_chung_lr','subset/vn20','subset']:
    if os.path.isdir(d):
        left=os.listdir(d)
        if left: print('CÒN LẠI trong', d, left)
        else: os.rmdir(d)
with open('_BAN_DO_DI_CHUYEN_20261111.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['duong_dan_cu','duong_dan_moi']); w.writerows(M)
print('đã chuyển', len(M), 'mục')
