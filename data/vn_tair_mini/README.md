# VN-TAIR-Mini — Real-World Vietnamese Scene Text Restoration Benchmark

Bộ dữ liệu kiểm thử **VN-TAIR-Mini** được trích lọc từ bộ dữ liệu chuẩn **VinText** (VinAI Research, CVPR 2021 — *Dictionary-guided Scene Text Recognition*) nhằm đánh giá hiện tượng **mất dấu / ảo giác dấu tiếng Việt (Vietnamese Diacritic Hallucination)** trong bài toán Text-Aware Image Restoration (có **điểm cộng** theo `LM-code_requirements.pdf`, Mục I.2 & II.4).

## Quy trình xây dựng tự động & tái lập 100%

Toàn bộ 50 cặp ảnh thật (`vn_001` – `vn_050`) được tạo tự động bằng `src/download_vintext_and_build.py`:

```bash
# Bước 1: Tải VinText archive chính thức (Google Drive ID: 1UUQhNvzgpZy7zXBFQp0Qox-BBjunZ0ml)
python src/download_vintext_and_build.py --download_only

# Bước 2: Lọc ảnh nét giàu dấu tiếng Việt, cắt vùng 512x512 theo đa giác chữ & tạo 3 mức suy thoái
python src/download_vintext_and_build.py --build_only --num_samples 50 --levels 1 2 3 --seed 25
```

### Tiêu chí lọc chất lượng & gắn nhãn
1. **Nguồn:** Tập kiểm thử (`test_image/` & `unseen_test_images/`) của VinText với nhãn đa giác & chuỗi ký tự tiếng Việt đã được người thật kiểm duyệt.
2. **Polygon-aware cropping ($512\times 512$):** Neo khung cắt quanh cụm chữ có dấu tiếng Việt rõ nhất, loại bỏ toàn bộ chữ bị cắt lẹm ở mép khung và các vùng `###` không đọc được.
3. **3 mức suy thoái mù (Blind Degradation):** Mô phỏng Real-ESRGAN gồm Gaussian blur + giảm độ phân giải + nhiễu cảm biến Gaussian + nén JPEG ở 3 mức tăng dần (`LQ_lv1` Mild, `LQ_lv2` Moderate, `LQ_lv3` Severe).
4. **Cấu trúc đầu ra:**
   - `HQ/`: 50 ảnh biển hiệu / cảnh đường phố Việt Nam thật (`512×512`)
   - `LQ_lv1/`, `LQ_lv2/`, `LQ_lv3/`: 3 mức suy thoái tương ứng
   - `annotations.json`: Nhãn chữ thật (UTF-8 NFC) + bounding box sau khi chuẩn hóa về tọa độ `512×512` + `source_id` gốc của VinText.
