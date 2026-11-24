# LogoSpot 52 v6 — VN20 tách symbol/text

Kế thừa v5 (split, nhóm cảnh, seed 42, ảnh tăng cường offline). Thay nhãn 10 thương hiệu VN trong gói sửa: symbol và wordmark tách rời là hai box cùng class. Xem CHANGELOG.md, summary.json, lineage_vn20_relabel.csv, excluded.json.

5121 ảnh, 16052 box, 52 lớp. YOLO ID 0–51 (labels/), COCO 1–52 (annotations/instances_{train,val,test}.json). Sau khi chuyển máy: python configure_dataset.py --output data.yaml.

Val/test không tăng cường. Ảnh tăng cường không phải cảnh độc lập. Kiểm tra: validation.json, validation_checks.json, qa/.
