# VN-TAIR-Mini — Pilot Vietnamese Scene Text Restoration Benchmark

Bộ dữ liệu nhỏ này dùng để đánh giá hiện tượng **mất dấu / ảo giác dấu tiếng Việt (Vietnamese Diacritic Hallucination)** trong bài toán Text-Aware Image Restoration (có **điểm cộng** theo `LM-code_requirements.pdf`, Mục I.2 & II.4).

## Quy trình tạo nhanh 50–150 ảnh (chỉ mất ~20–30 phút)

1. **Chuẩn bị ảnh HQ rõ nét (`data/vn_tair_mini/raw_hq/`):**
   - Cách nhanh nhất: lấy 50–150 ảnh biển hiệu / bảng chỉ dẫn tiếng Việt có độ phân giải tốt từ bộ mở **VinText** (VinAI Vietnamese Scene Text) hoặc **BKAI-IGH**, hoặc tự chụp bằng điện thoại ngoài đường (biển tên quán, biển giao thông, bảng chỉ dẫn, bao bì sản phẩm).
   - Ưu tiên các ảnh có dấu đặc trưng dễ nhầm lẫn: `ă, â, đ, ê, ô, ơ, ư` và 5 dấu thanh (`sắc, huyền, hỏi, ngã, nặng`), ví dụ: `PHỞ`, `CƠM`, `CẤM ĐỖ`, `ĐƯỜNG`, `TRƯỜNG`, `NHÀ THUỐC`.

2. **Sinh ảnh 512×512 HQ và các mức suy thoái LQ (Lv1 / Lv2 / Lv3):**
   ```bash
   python src/build_vn_tair_mini.py \
       --raw_dir data/vn_tair_mini/raw_hq \
       --out_dir data/vn_tair_mini \
       --levels 1 2 3 \
       --seed 25
   ```
   Script sẽ tự động:
   - Cắt/resize ảnh rõ nét về `512×512` vào `HQ/`
   - Áp dụng pipeline suy thoái mô phỏng Real-ESRGAN (Gaussian/motion blur + downsampling + Gaussian noise + JPEG compression) theo 3 mức độ `LQ_lv1`, `LQ_lv2`, `LQ_lv3`
   - Tạo sẵn file `annotations_template.json` để bạn điền nhãn text thật (hoặc dùng `--auto_ocr` để điền nháp tự động bằng EasyOCR/PaddleOCR rồi rà soát lại bằng tay cho chuẩn 100%).

3. **Rà soát nhãn (`annotations.json`):**
   Cấu trúc JSON gọn nhẹ, tương thích trực tiếp với `src/evaluate.py`:
   ```json
   {
     "vn_001": {
       "texts": ["PHỞ BÒ HÀ NỘI", "ĐẶC BIỆT"],
       "category": "storefront"
     }
   }
   ```
