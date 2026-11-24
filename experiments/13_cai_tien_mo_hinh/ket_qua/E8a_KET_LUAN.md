# E8a_nwdassign — KHÔNG ĐẠT: huấn luyện phân kỳ ở cả hai seed (21/11/2026)

- Môi trường giống hệt E7 trên v6.1 (Python 3.13.16, torch 2.11.0+cu130, Ultralytics 8.4.174, 2×Tesla T4, DDP, batch 16);
  thay đổi duy nhất là độ khớp TAL = 0,5·CIoU + 0,5·NWD (C = 32 px).
- Seed 42 (log: E8a_nwdassign_seed42_LOG_PHAN_KY.ipynb): mAP@0.5:0.95 validation tăng đến 0,449 ở epoch 5, sau đó sụp
  (0,196 ở epoch 6, ≈ 0 từ epoch 8). cls_loss train: 2,32 (ep 5) → 2,44 (ep 8) → 20,1 (ep 10) → 658 (ep 34) → 2,1·10⁴ (ep 50).
  E7 cùng seed: cls_loss 2,09 (ep 5) → 1,58 (ep 8) → 1,37 (ep 10), giảm đều; mAP 0,589 ở epoch 10.
- Seed 2026: best.pt đạt 0,323 (E7: 0,723); notebook dừng ở kiểm tra "Loss NaN/Inf".
- Không phải lỗi số học trong bản vá (NWD tính FP32, có chặn; không có NaN ở các epoch đầu): nhánh phân loại phân kỳ dần
  từ epoch 8. Suy luận (chưa kiểm chứng): NWD với C = 32 px làm đổi điểm mục tiêu (target score) của nhánh phân loại và
  thứ tự chọn mẫu dương, nhất là với logo lớn.
- Theo QUY_TAC_NHAN_CAI_TIEN.json: không đạt, không đưa vào giai đoạn 2. Không dò lại trọng số w sau khi đã thấy kết quả.
