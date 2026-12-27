# Hướng dẫn Triển khai Thực nghiệm & Hoàn thiện Báo cáo ĐACK (TAIR / TeReDiff)

Toàn bộ khung mã nguồn, tập kiểm thử tiếng Việt mẫu, notebook GPU và bản nháp báo cáo chuẩn ACL Short Paper đã được dựng sẵn trong thư mục này.

## 1. Cấu trúc thư mục dự án

- `external/TAIR/` — Repo chính thức `cvlab-kaist/TAIR` (giữ nguyên gốc).
- `configs/benchmark_config.yaml` — Cấu hình toàn bộ Track A (`raw_lq`, `swinir`, `diffbir_v21`, `terediff_null`, `terediff_official`), Track B (`caas_terediff_k5`, `caas_terediff_stable`, `ext_ocr_terediff`) và lưới ablation.
- `src/caas_sampler.py` — **Đóng góp kỹ thuật cốt lõi (CAAS-TeReDiff)**:
  - Warmup skip (`warmup_steps=10`) + Adaptive-step spotting (`update_interval=5`)
  - Joint Confidence Gating (`det_score × char_conf` từ `results_per_img.rec_scores`) + Temporal Consensus
  - Fix bug empty prompt & OpenCLIP embedding cache
  - Hỗ trợ `external_ocr` cho tiếng Việt (vượt giới hạn 96 ký tự ASCII của `TESTR`)
- `src/run_benchmark.py` — Script chạy thống nhất mọi baseline & phương pháp đề xuất, tự ghi log latency, VRAM peak, số lần gọi TESTR & CLIP (`run_stats.json`).
- `src/evaluate.py` — Bộ đánh giá tổng hợp: Word P/R/F1, **CER**, **NED**, **Diacritic Retention Rate** (tiếng Việt), 8 chỉ số IQA (`pyiqa`), tự xuất bảng **Markdown** và **LaTeX (`summary_table.tex`)**.
- `src/build_vn_tair_mini.py` — Công cụ tạo bộ dữ liệu tiếng Việt **VN-TAIR-Mini** (3 mức suy thoái Lv1–Lv3 + tạo sẵn file nhãn JSON).
- `src/visualize_results.py` — Tạo hình so sánh trực quan kèm khung zoom-in vùng chữ cho báo cáo ACL.
- `notebooks/TAIR_Experiments_Colab.ipynb` — Notebook chạy trọn gói từ đầu đến cuối trên GPU Google Colab / Kaggle.
- `report/main.tex` & `report/references.bib` — Khung báo cáo **ACL Short Paper** (tiếng Anh, ≤ 4 trang chính, đúng 9 mục của `LM-code_requirements.pdf`, kèm `acl.sty` và `acl_natbib.bst`).

## 2. Quy trình chạy thực nghiệm trên GPU (Colab / Kaggle)

1. **Upload lên Google Drive** (thư mục `MyDrive/NLP_Final_TAIR/`):
   - Copy các thư mục `src/`, `configs/`, `data/`, `notebooks/` vào Drive.
   - *(Khuyến nghị để ăn điểm cộng tiếng Việt)*: Gom 50–100 ảnh biển hiệu tiếng Việt thật (từ VinText/BKAI hoặc tự chụp) bỏ vào `data/vn_tair_mini/raw_hq/` và chạy `src/build_vn_tair_mini.py` để tạo cặp HQ/LQ thật thay cho 6 ảnh smoke test mẫu.
2. **Mở `notebooks/TAIR_Experiments_Colab.ipynb` trên Google Colab** (chọn Runtime → Change runtime type → GPU T4 / L4 / A100).
3. **Chạy lần lượt Step 1 → Step 8**:
   - Step 1–4: Cài môi trường, tải pretrained weights (`DiffBIR v2.1`, `SD 2.1`, `SwinIR`, `terediff_stage3.pt`) và dataset `Real-Text`.
   - Step 5–6: Chạy Track A + Track B + Ablation (`K = 1, 3, 5, 10`).
   - Step 7: Chạy kiểm thử tiếng Việt trên `VN-TAIR-Mini`.
   - Step 8: Tự động xuất `summary_table.tex`, `metrics_summary.json`, `per_image_metrics.csv` và hình zoom-in `report/figures/qualitative_real_text.png`.
4. **Hoàn thiện báo cáo & nộp bài (Step 9)**:
   - Upload toàn bộ thư mục `report/` lên **Overleaf** (chọn compiler `pdfLaTeX`).
   - Dán số liệu từ `summary_table.tex` và hình từ `report/figures/` vào các vị trí `[TODO]` trong `report/main.tex`, kiểm tra phần nội dung chính **không quá 4 trang** (trước References).
   - Chạy Step 9 để nén `TAIR_Final_Project_Submission.zip` lên Google Drive, bật chia sẻ *Anyone with the link can view*, dán link vào Mục 9 của `report/main.tex`, biên dịch ra PDF để nộp trước hạn **31/12/2026**.
