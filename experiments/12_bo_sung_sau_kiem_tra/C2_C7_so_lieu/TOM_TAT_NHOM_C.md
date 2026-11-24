# Nhóm C – số liệu tính lại từ file dự đoán đã lưu (15/11/2026)
Không chạy lại mô hình, không dùng test để chọn gì. Nguồn: GT v6.1, det val/test của E7 (seed 42, 2026), metrics_val sàng lọc.
Quy tắc phân loại lỗi: ghép 1-1 cùng lớp IoU>=0,5 = TP; còn lại: khác lớp IoU>=0,5 = nhầm lớp; cùng lớp IoU>=0,1 = định vị kém; còn lại = bỏ sót. P, R trung bình theo lớp.

## C2b – tỉ lệ hộp nhỏ (<32² px) trong v6.1
| Tập | Ảnh QT / VN | Hộp QT | Hộp VN | % nhỏ QT | % nhỏ VN |
|---|---|---|---|---|---|
| train | 2449 / 1500 | 6660 | 6011 | 17,7 | 44,9 |
| val | 336 / 241 | 874 | 963 | 12,5 | 46,3 |
| test | 335 / 243 | 866 | 952 | 10,3 | 45,1 |

## C2/C6 – phân tích lỗi val v6.1, E7 một lượt @0,445
| | seed 42 | seed 2026 |
|---|---|---|
| P / R | 0,939 / 0,808 | 0,939 / 0,817 |
| TP | 1429 | 1441 |
| Bỏ sót (trong đó nhỏ) | 390 (245) | 382 (240) |
| Định vị kém / nhầm lớp | 17 / 1 | 13 / 1 |
| Recall QT nhỏ/vừa/lớn | 0,514 / 0,818 / 0,931 | 0,569 / 0,829 / 0,950 |
| Recall VN nhỏ/vừa/lớn | 0,554 / 0,826 / 0,952 | 0,549 / 0,826 / 0,932 |
SAHI-lọc seed 2026 @0,60 (cùng quy tắc): TP 1510, bỏ sót 315 (174 nhỏ), định vị kém 12; P 0,950, R 0,841; QT 0,651/0,827/0,938, VN 0,686/0,848/0,923.
(Doc đang ghi 323/176/4 do dùng quy tắc định vị khác; TP 1510 trùng khớp.)

Câu gợi ý: "Gần như toàn bộ lỗi là bỏ sót (382/396 lỗi ở seed 2026), trong đó 63% là logo nhỏ; nhầm lớp chỉ 1 trường hợp. Khi so trong cùng nhóm kích thước, recall của nhóm quốc tế và nhóm Việt Nam gần như bằng nhau (logo nhỏ 0,57 và 0,55; logo vừa 0,83 và 0,83), nên khoảng cách giữa hai nhóm chủ yếu đến từ tỉ lệ logo nhỏ (45% ở nhóm Việt Nam so với 10-18% ở nhóm quốc tế, Bảng 2.x) chứ không phải vì thương hiệu Việt Nam khó nhận dạng hơn."

## C3 – test, một lượt
| | seed 42 | seed 2026 | TB |
|---|---|---|---|
| AP / AP50 | 0,7345 / 0,8913 | 0,7326 / 0,8921 | |
| AP50 QT / VN | 0,9358 / 0,8201 | 0,9332 / 0,8263 | 0,935 / 0,823 |
| P / R @0,445 | 0,948 / 0,827 | 0,944 / 0,840 | 0,946 / 0,834 |

## C4 – Bảng 3.3 chấm lại bằng pycocotools (val v6)
| Mô hình | mAP50 | mAP | AP-s | QT | VN | QT50 | VN50 | P (Ult) | R (Ult) | Tham số (M) | ms | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 0,772 | 0,604 | 0,231 | 0,714 | 0,428 | 0,868 | 0,618 | 0,911 | 0,711 | 11,2 | 11,0 | 90 |
| YOLOv9s | 0,771 | 0,614 | 0,243 | 0,721 | 0,443 | 0,861 | 0,625 | 0,901 | 0,723 | 7,3 | 19,1 | 52 |
| YOLOv10s | 0,792 | 0,625 | 0,290 | 0,732 | 0,454 | 0,880 | 0,651 | 0,933 | 0,724 | 8,1 | 11,5 | 87 |
| YOLO11s | 0,798 | 0,626 | 0,281 | 0,736 | 0,450 | 0,896 | 0,641 | 0,892 | 0,748 | 9,4 | 12,1 | 83 |
| YOLO26s | 0,792 | 0,632 | 0,297 | 0,742 | 0,456 | 0,889 | 0,637 | 0,874 | 0,739 | 10,0 | 13,3 | 75 |
| RT-DETR-L | 0,847 | 0,673 | 0,347 | 0,765 | 0,526 | 0,916 | 0,736 | 0,912 | 0,797 | 32,9 | 68,0 | 15 |
| RF-DETR-S | 0,778 | 0,611 | 0,215 | 0,724 | 0,430 | 0,871 | 0,630 | – | – | 31,9* | 34,3* | 29* |
*RF-DETR-S: độ trễ/tham số đo trên mô hình chỉ-QT ở 512 px.
Hệ quả: câu RQ1 ở Bảng 3.17 "ba YOLO mới ngang nhau (0,628-0,629)" → "0,625-0,632, YOLO26s cao nhất".

## C7 – AP theo lớp (TB 2 seed, E7 một lượt)
QT 32 lớp: AP test TB 0,790 (0,626-0,936), không lớp nào <0,5. VN 20 lớp: TB 0,644 (0,436-0,794), 2 lớp <0,5 (vnpt 0,436; fpt 0,495).
| Lớp | Nhóm | AP val | AP test |
|---|---|---|---|
| singha | QT | 0.877 | 0.936 |
| ferrari | QT | 0.911 | 0.936 |
| ups | QT | 0.870 | 0.920 |
| texaco | QT | 0.701 | 0.914 |
| google | QT | 0.843 | 0.889 |
| starbucks | QT | 0.847 | 0.889 |
| shell | QT | 0.899 | 0.887 |
| guinness | QT | 0.669 | 0.866 |
| corona | QT | 0.877 | 0.858 |
| fosters | QT | 0.739 | 0.840 |
| carlsberg | QT | 0.764 | 0.826 |
| paulaner | QT | 0.871 | 0.820 |
| stellaartois | QT | 0.746 | 0.817 |
| rittersport | QT | 0.776 | 0.800 |
| tsingtao | QT | 0.806 | 0.800 |
| becks | QT | 0.779 | 0.797 |
| chimay | QT | 0.676 | 0.793 |
| ford | QT | 0.817 | 0.769 |
| heineken | QT | 0.724 | 0.763 |
| bmw | QT | 0.801 | 0.762 |
| fedex | QT | 0.823 | 0.756 |
| aldi | QT | 0.829 | 0.748 |
| erdinger | QT | 0.869 | 0.744 |
| esso | QT | 0.748 | 0.735 |
| apple | QT | 0.674 | 0.733 |
| hp | QT | 0.754 | 0.728 |
| pepsi | QT | 0.609 | 0.693 |
| dhl | QT | 0.715 | 0.674 |
| milka | QT | 0.671 | 0.661 |
| nvidia | QT | 0.607 | 0.643 |
| adidas | QT | 0.706 | 0.641 |
| cocacola | QT | 0.634 | 0.626 |
| vietinbank | VN | 0.812 | 0.794 |
| vpbank | VN | 0.620 | 0.749 |
| viettel | VN | 0.764 | 0.738 |
| mbbank | VN | 0.575 | 0.733 |
| acb | VN | 0.752 | 0.715 |
| vinfast | VN | 0.514 | 0.694 |
| bidv | VN | 0.804 | 0.687 |
| sabeco | VN | 0.666 | 0.674 |
| vietcombank | VN | 0.600 | 0.670 |
| mobifone | VN | 0.578 | 0.670 |
| techcombank | VN | 0.540 | 0.662 |
| canifa | VN | 0.496 | 0.654 |
| owen | VN | 0.601 | 0.614 |
| bitis | VN | 0.786 | 0.602 |
| vinamilk | VN | 0.642 | 0.601 |
| thtruemilk | VN | 0.590 | 0.596 |
| yody | VN | 0.494 | 0.551 |
| agribank | VN | 0.647 | 0.544 |
| fpt | VN | 0.772 | 0.495 |
| vnpt | VN | 0.593 | 0.436 |

## C5 – RQ4 độ bền (val v6, 4 checkpoint, chạy RTX 3060 15/11)
Kiểm tra: AP sạch khớp số đã lưu cả 4 checkpoint (sai lệch ≤0,0003).

| Điều kiện | Chỉ số | A0 s42 | A1 s42 | A0 s2026 | A1 s2026 | A1−A0 (TB 2 seed) |
|---|---|---|---|---|---|---|
| sach | all AP | 0.706 | 0.698 | 0.702 | 0.698 | -0.006 |
| sach | all AP50 | 0.883 | 0.879 | 0.882 | 0.876 | -0.005 |
| sach | all APs | 0.438 | 0.428 | 0.431 | 0.439 | -0.001 |
| sach | QT AP | 0.775 | 0.765 | 0.770 | 0.761 | -0.009 |
| sach | VN AP | 0.598 | 0.593 | 0.595 | 0.598 | -0.002 |
| down05 | all AP | 0.680 | 0.673 | 0.674 | 0.676 | -0.003 |
| down05 | all AP50 | 0.850 | 0.841 | 0.851 | 0.852 | -0.004 |
| down05 | all APs | 0.384 | 0.360 | 0.358 | 0.383 | +0.000 |
| down05 | QT AP | 0.753 | 0.743 | 0.748 | 0.740 | -0.009 |
| down05 | VN AP | 0.567 | 0.563 | 0.559 | 0.575 | +0.006 |
| blur_k5s1 | all AP | 0.688 | 0.684 | 0.683 | 0.685 | -0.001 |
| blur_k5s1 | all AP50 | 0.858 | 0.851 | 0.859 | 0.863 | -0.002 |
| blur_k5s1 | all APs | 0.373 | 0.368 | 0.372 | 0.399 | +0.011 |
| blur_k5s1 | QT AP | 0.763 | 0.755 | 0.761 | 0.752 | -0.008 |
| blur_k5s1 | VN AP | 0.570 | 0.572 | 0.562 | 0.580 | +0.010 |
| blur_k9s2 | all AP | 0.612 | 0.622 | 0.608 | 0.614 | +0.008 |
| blur_k9s2 | all AP50 | 0.779 | 0.789 | 0.771 | 0.784 | +0.011 |
| blur_k9s2 | all APs | 0.228 | 0.238 | 0.218 | 0.250 | +0.021 |
| blur_k9s2 | QT AP | 0.701 | 0.704 | 0.692 | 0.693 | +0.002 |
| blur_k9s2 | VN AP | 0.474 | 0.495 | 0.478 | 0.490 | +0.016 |
| down05_blur | all AP | 0.659 | 0.661 | 0.653 | 0.659 | +0.004 |
| down05_blur | all AP50 | 0.831 | 0.828 | 0.826 | 0.835 | +0.003 |
| down05_blur | all APs | 0.318 | 0.315 | 0.316 | 0.349 | +0.015 |
| down05_blur | QT AP | 0.737 | 0.738 | 0.731 | 0.728 | -0.001 |
| down05_blur | VN AP | 0.537 | 0.541 | 0.531 | 0.551 | +0.012 |

Đọc: mức nhẹ/vừa (down05, blur k5σ1, kết hợp) A1−A0 trong khoảng ±0,01 và đổi dấu giữa hai seed → không khác biệt. Chỉ blur nặng k9σ2 (ngoài khoảng huấn luyện) A1 hơn A0 ở cả 2 seed: AP +0,008, AP-small +0,021, VN +0,016; mức sụt khi làm mờ nặng giảm từ −0,094 (A0) xuống −0,080 (A1). Cái giá trên ảnh sạch −0,006 AP. Kết luận: lợi ích nhỏ, chỉ thấy ở ảnh mờ nặng, 2 seed chưa đủ khẳng định.
