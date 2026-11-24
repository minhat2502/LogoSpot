# Lưu dự đoán thô: full image @1280 và các lát 640 (overlap 0.25) ở imgsz 1280 và 640.
import json,sys,pickle,time,os,numpy as np,torch
from PIL import Image
from ultralytics import YOLO
from sahi.slicing import get_slice_bboxes
torch.set_num_threads(2)
seed=sys.argv[1]; m=YOLO(f'e7_{seed}_best.pt')
g=json.load(open('instances_val.json'))
out=f'raw_{seed}.pkl'
R=pickle.load(open(out,'rb')) if os.path.exists(out) else {}
def pred(img,sz):
    r=m.predict(img,imgsz=sz,conf=0.001,iou=0.7,max_det=300,verbose=False)[0]
    return np.concatenate([r.boxes.xyxy.numpy(),r.boxes.conf.numpy()[:,None],r.boxes.cls.numpy()[:,None]],1)
t0=time.time()
for k,im in enumerate(g['images']):
    if im['id'] in R: continue
    img=np.asarray(Image.open('val_img/'+im['file_name']).convert('RGB'))[:,:,::-1].copy()
    H,W=img.shape[:2]
    rec={'full':pred(img,1280),'s1280':[],'s640':[]}
    if max(H,W)>640:
        for (x1,y1,x2,y2) in get_slice_bboxes(H,W,640,640,False,0.25,0.25):
            crop=img[y1:y2,x1:x2]
            for key,sz in (('s1280',1280),('s640',640)):
                p=pred(crop,sz); p[:,[0,2]]+=x1; p[:,[1,3]]+=y1
                rec[key].append(((x1,y1,x2,y2),p))
    R[im['id']]=rec
    if k%20==0:
        pickle.dump(R,open(out,'wb')); print(k,round(time.time()-t0),flush=True)
pickle.dump(R,open(out,'wb')); print('done',time.time()-t0)
