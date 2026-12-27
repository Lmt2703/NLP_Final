# Text-Aware Image Restoration with Diffusion Models (TAIR / TeReDiff)

## Tài liệu Phân tích Kỹ thuật & Chuẩn bị Slide Thuyết trình Seminar

- **Bài báo nền tảng (Reference Paper):** Jaewon Min\*, Jin Hyeon Kim\*, Paul Hyunbin Cho, Jaeeun Lee, Jihye Park, Minkyu Park, Sangpil Kim†, Hyunhee Park†, Seungryong Kim† (KAIST AI, Korea University, Yonsei University, Samsung Electronics), *Text-Aware Image Restoration with Diffusion Models*, `arXiv:2506.09993v2 [cs.CV]`, 3 Jul 2025 (`2506.09993v2.pdf`).
- **Liên kết gốc:** Paper: <https://arxiv.org/abs/2506.09993> | Project page: <https://cvlab-kaist.github.io/TAIR/>
- **Tài liệu yêu cầu chính thức:** `LM-code_requirements.pdf` (*Yêu cầu chung áp dụng cho tất cả đề tài LM* — Phần I: Tổng quan đồ án, Phần II: Yêu cầu cho Seminar [tối đa **20 slides**], Phần III: Yêu cầu cho Báo cáo cuối kỳ [ACL Short Paper, tiếng Anh, tối đa 4 trang chính]).

> **Nguyên tắc thiết kế slide & phân định phạm vi:**
> - **Tinh gọn, trực quan, không nhồi công thức & bảng kết quả paper lên slide:** Tuân thủ hướng dẫn của `LM-code_requirements.pdf` (Phần II, tr. 4 & 6): ưu tiên hình ảnh thật, sơ đồ luồng xử lý đúng chỗ và bảng so sánh; không trình bày chi tiết công thức loss hay các bảng kết quả thực nghiệm dài của bài báo gốc trên slide (toàn bộ công thức và bảng số chi tiết của paper được lưu ở **Phụ lục B** phục vụ Q&A).
> - **Phân định rõ Paper vs. Kế hoạch nhóm:** Các số liệu tham chiếu (ví dụ tỷ lệ OCR giảm trên Real-Text hay kết quả của TeReDiff) là kết quả công bố từ `2506.09993v2.pdf`. Hiện tại dự án đang ở **giai đoạn Seminar / Khảo sát & Thiết kế phương án** (chưa có mã nguồn và kết quả tự chạy — phù hợp với lưu ý ở `LM-code_requirements.pdf`, Phần II, tr. 6).

**Hướng dẫn sử dụng tài liệu:**
- Giữ thư mục `assets/` cùng cấp với file `TAIR_Slide_Notes.md` để hiển thị toàn bộ **7 hình ảnh PNG** đang sử dụng (`figure_1.png`, `figure_4.png`, `figure_6.png`, `problem_example.png`, `text_spotting_visual.png`, `dataset_pipeline.png`, `terediff_pipeline.png`).
- Mỗi slide gồm 2 phần: **`Slide Content`** (tiếng Anh cô đọng, sẵn sàng đưa lên slide) và **`Giải thích kỹ thuật & Ghi chú thuyết trình`** (tiếng Việt giúp người trình bày nắm chắc bản chất và trả lời phản biện).
- Tổng cộng **14 slides** (bao gồm Slide 1 tiêu đề và Slide 14 tài liệu tham khảo), đáp ứng giới hạn **≤ 20 slides** và bao phủ đầy đủ **9/9 mục bắt buộc** của Phần II trong `LM-code_requirements.pdf`.

---

## Mục lục & Ánh xạ với Yêu cầu Seminar (`LM-code_requirements.pdf`, Phần II)

| Phần | Slides | Nội dung chính | Đáp ứng mục Yêu cầu Seminar |
|---|---:|---|---|
| **Mở đầu** | 1 | Title & Thông tin đề tài | Slide tiêu đề (trong giới hạn ≤ 20 slides) |
| **Part I. Giới thiệu & Động lực** | 2–3 | Bối cảnh, ứng dụng thực tế (`figure_4.png`), Text–Image Hallucination (`figure_1.png`) | **Mục II.1** — Giới thiệu và động lực |
| **Part II. Mô tả bài toán** | 4 | Phát biểu TAIR, Phạm vi (In/Out-of-scope), Input/Output & Ví dụ ảnh thật (`problem_example.png`) | **Mục II.2** — Mô tả bài toán |
| **Part III. Phương pháp liên quan** | 5–6 | Image Restoration (CNN/GAN/Transformer/Diffusion), Scene Text Spotting (`text_spotting_visual.png`), Text SR & Research Gap | **Mục II.3** — Các hướng tiếp cận/phương pháp liên quan |
| **Part IV. Dữ liệu** | 7–8 | SA-Text, Real-Text, cấu trúc I/O, chia tập, Pipeline 4 bước (`dataset_pipeline.png`), hạn chế & hướng tiếng Việt | **Mục II.4** — Dữ liệu (kèm đề xuất tiếng Việt có điểm cộng) |
| **Part V. Phương pháp tham khảo chính** | 9 | Tổng quan TeReDiff (không công thức): Kiến trúc 3 module (`terediff_pipeline.png`), 3-Stage Training, Dynamic Prompting (`figure_6.png`) & Key Takeaways | Cơ sở phương pháp từ `2506.09993v2.pdf` |
| **Part VI. Định hướng đồ án của nhóm** | 10–12 | Phương pháp dự kiến & Baselines, Kế hoạch thực nghiệm & Độ đo, Kế hoạch phân tích định lượng & định tính | **Mục II.5, II.6, II.7** — Mô hình dự kiến, Thực nghiệm & Phân tích |
| **Part VII. Hạn chế & Hướng phát triển** | 13 | Đánh giá phản biện, 6 hướng phát triển (gồm tiếng Việt) & Lộ trình thực hiện | **Mục II.8** — Hướng phát triển |
| **Kết thúc** | 14 | Tài liệu tham khảo đầy đủ & Ghi nguồn hình ảnh | **Mục II.9** — Tài liệu tham khảo |
| **Phụ lục cho người thuyết trình** | A–C | Bảng kiểm Requirements, Cẩm nang Toán học & Số liệu Paper (Tables 2–10), Thời lượng & Q&A | *Không tính vào 14 slides* — Tài liệu hậu trường ôn tập |

---

# Mở đầu

## Slide 1. Title

### Slide Content

**NATURAL LANGUAGE PROCESSING / AI FINAL PROJECT — SEMINAR**

# Text-Aware Image Restoration with Diffusion Models

**Preserving Visual Fidelity and Textual Legibility in Degraded Natural Scenes**

*Reference Paper: Min et al., arXiv:2506.09993v2 (Jul 2025) — SA-Text & TeReDiff*

- **Group Members:** [Họ tên thành viên]
- **Topic Code:** [Mã đề tài LMxx]
- **Instructor / Supervisor:** [Tên giảng viên]
- **Institution:** University of Science, VNU-HCM (HCMUS)

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Thông điệp mở đầu (15–20 giây):** Đề tài nghiên cứu bài toán **Text-Aware Image Restoration (TAIR)** — phục hồi ảnh tự nhiên bị suy giảm chất lượng sao cho **vừa sắc nét về thị giác (visual fidelity), vừa bảo toàn chính xác nội dung chữ viết (textual fidelity)**.
- **Lưu ý trình bày:** Nhấn mạnh ngay từ đầu rằng seminar này trình bày bài toán, khảo sát các hướng tiếp cận, ý tưởng cốt lõi của bài báo nền tảng **TeReDiff (`arXiv:2506.09993v2`)** và **kế hoạch thực nghiệm/phân tích dự kiến** cho đồ án cuối kỳ.

---

# Part I. Giới thiệu và Động lực (Mục II.1)

## Slide 2. Motivation & Practical Applications

### Slide Content

**Why Text-Aware Image Restoration Matters**

- **Context:** Real-world images captured under blur, sensor noise, low resolution, or JPEG compression often contain critical scene text.
- **Limitation of conventional IR:** Standard restoration models optimize global visual aesthetics while ignoring character-level semantics.
- **High-stakes failure:** Even a single corrupted character can invert or destroy semantic meaning (e.g., `O` ↔ `0`, `E` ↔ `F`, or Vietnamese diacritics `Cấm đỗ` → `Cầm đồ`).

![Examples of natural scene text from SA-Text](assets/figure_4.png)

*Nguồn: Figure 4 (`2506.09993v2.pdf`, Sec. 3.2, p. 5) — Ví dụ thực tế về scene text đa dạng kích thước, phông chữ, góc xoay trong cảnh tự nhiên.*

**Key Real-World Applications:**

| Practical Application | Role of Scene Text | Consequence of Corrupted Text |
|---|---|---|
| **Street Sign Understanding** | Speed limits, directions, warnings | Safety risks in ADAS / autonomous driving |
| **Document Digitization** | Scanned/photographed records, receipts | Downstream OCR failure & data loss |
| **Storefront & Signage Reading** | Shop names, product labels, building signs | Wrong entity indexing & visual search |
| **AR Navigation** | Real-time signage overlays & translation | Misleading navigation cues |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Bố cục gợi ý khi dựng PowerPoint:** Hiển thị dải ảnh thật `figure_4.png` làm điểm nhấn trực quan, bên dưới trình bày 4 ứng dụng dưới dạng **4 thẻ (cards) có icon** hoặc bảng 4 dòng ngắn gọn — *không vẽ mũi tên phân nhánh từ TAIR xuống 4 ứng dụng vì đây là các ứng dụng thực tế, không phải 4 nhánh kỹ thuật của bài toán*.
- **Bối cảnh xuất hiện bài toán (`2506.09993v2.pdf`, Sec. 1, p. 2):** Ảnh chụp ngoài thực tế thường chịu suy thoái phức tạp (mờ chuyển động, mất nét, nhiễu cảm biến, nén mạnh, độ phân giải thấp). Các hệ thống phục hồi ảnh dựa trên Diffusion Models (StableSR, DiffBIR, SeeSR, SUPIR, FaithDiff) tạo ảnh rất sắc nét trên cảnh tự nhiên, nhưng lại **bỏ quên độ chính xác của văn bản**.
- **Tính khác biệt của văn bản so với kết cấu (texture) thông thường:** Nếu lá cây, tường gạch hay mây trời bị tái tạo hơi khác ảnh gốc, mắt người vẫn chấp nhận là hợp lý. Nhưng với văn bản, **một nét vẽ sai có thể biến ký tự này thành ký tự khác**, làm hỏng hoàn toàn ngữ nghĩa.
- **Nguồn trích dẫn trong paper (Sec. 1, p. 2):** Số hóa tài liệu [59, 3, 42, 19, 20], hiểu biển báo giao thông [105, 73, 17], và điều hướng AR (TextSLAM [41]).

---

## Slide 3. Core Challenge — Text–Image Hallucination

### Slide Content

**Text–Image Hallucination in Diffusion Restoration** `[Paper — Min et al., 2025]`

- **Mechanism:** Pretrained diffusion models rely heavily on strong **generative priors** learned from large-scale natural image datasets.
- **Phenomenon:** Under degradation, models synthesize **visually sharp yet semantically wrong** text-like strokes (*text–image hallucination*).
- **Core Evidence (Real-Text benchmark, Table 3):** Raw blurry LQ inputs achieve **47.08%** E2E recognition F1, yet **all 8 existing IR baselines drop below raw LQ (27.25%–42.53%)** because hallucinated strokes break OCR!

![Figure 1 — TAIR qualitative comparison showing text–image hallucination](assets/figure_1.png)

*Nguồn: Figure 1 (`2506.09993v2.pdf`, p. 1) — So sánh trực quan: các mô hình Diffusion IR trước đây phục hồi chữ sắc nét nhưng sai chính tả (`IMO GENTILE` → `IMO GATTCLE` / `IMO GXNTILE`; `POLITIE` → `PÖLLTSE` / `POLIIIE`), trong khi TeReDiff giữ đúng cấu trúc chữ gần sát GT.*

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Đây là slide trọng tâm giải thích động lực cốt lõi (`2506.09993v2.pdf`, Abstract & Sec. 1, p. 1–2):**
  - **Generative prior là gì?** Là phân phối thống kê về hình ảnh tự nhiên mà diffusion model (như Stable Diffusion) đã học trên hàng tỷ ảnh.
  - **Vì sao sinh ra Text–Image Hallucination?** Khi vùng chữ trong ảnh LQ bị mờ hoặc mất chi tiết cao tần mà không có tín hiệu giám sát nội dung văn bản (text supervision), quá trình khử nhiễu (denoising) sẽ tự "điền khuyết" bằng các nét trông giống chữ cái nhằm tối ưu tính chân thực thị giác. Kết quả là chữ rất sắc nét nhưng bị biến dạng nét, sai ký tự hoặc tạo ra "giả chữ" (gibberish glyphs).
- **Cách chỉ trực tiếp trên Figure 1 khi thuyết trình:**
  - Chỉ vào hàng trên (`IMO GENTILE`): Ảnh LQ bị mờ nhưng vẫn thoáng thấy chữ; sau khi qua `StableSR`, `SeeSR`, `SUPIR`, `DiffBIR`, `DiffBIRv2.1`, ảnh sắc nét hơn hẳn nhưng chữ bị bịa thành `OMO GZNTILE`, `IMO GXNTILE`, `IMO GANTILE`, `IMO SXNTILE`, `IMO GATTCLE`.
  - Chỉ vào hàng dưới (`POLITIE`): Các mô hình cũ biến chữ thành `PÖLLTSE`, `POLIIIE`, `POLICIE`, `PGLIYIE`.
- **Con số đắt giá để chốt động lực:** Nhấn mạnh phát hiện ở Table 3 (`2506.09993v2.pdf`, p. 8) — trên tập ảnh thật **Real-Text**, **phục hồi ảnh bằng các model hiện có còn làm điểm OCR tệ hơn cả để nguyên ảnh mờ ban đầu** (47.08% tụt xuống 27.25%–42.53%).

---

# Part II. Mô tả bài toán (Mục II.2)

## Slide 4. Problem Definition, Scope & Input–Output Specification

### Slide Content

**Text-Aware Image Restoration (TAIR)**

- **Problem Statement:** Given a degraded full-scene natural image $I_{LQ}$ containing arbitrary text instances, restore a high-quality image $\hat{I}_{HQ}$ that **jointly maximizes**:
  1. **Visual Fidelity:** Natural scene structure, texture, and perceptual quality.
  2. **Textual Fidelity:** Exact preservation and legibility of all original text instances.

![Visual Input–Output illustration of TAIR using real LQ and HQ scene images](assets/problem_example.png)

*Nguồn ảnh minh họa: Cắt cặp ảnh LQ và HQ (GT) từ Figure 8 (`2506.09993v2.pdf`, p. 17) để minh họa trực quan bài toán đầu vào – đầu ra mà chưa đề cập đến mô hình giải quyết cụ thể.*

**Input–Output Specification & Constraints:**

| Specification | Details |
|---|---|
| **Input ($I_{LQ}$)** | Degraded RGB full-scene image ($512\times 512\times 3$ in standard benchmark) under unknown blind degradation (blur, noise, downsampling, JPEG). **No ground-truth text is provided at inference time.** |
| **Output ($\hat{I}_{HQ}$)** | Restored RGB full-scene image ($512\times 512\times 3$) with sharp scene appearance and faithful, legible text. |
| **Concrete Example** | Input: Blurry, noisy race-car photo where `"Embratel"` is smeared → Desired Output: Sharp full scene where `"Embratel"` is faithfully readable without hallucinated strokes. |

**Project Scope (Phạm vi bài toán):**

| In-Scope (Tập trung giải quyết) | Out-of-Scope (Ngoài phạm vi) |
|---|---|
| • Full-scene natural images with multi-scale, multi-oriented/curved scene text.<br>• Blind synthetic degradations (3 severity levels) & real-world LR–HR pairs.<br>• Joint evaluation of image quality and end-to-end text spotting.<br>• *(Final project stretch)* Pilot test on Vietnamese diacritic scene text. | • Pure cropped-patch Text Super-Resolution without scene context.<br>• Document geometric unwarping / perspective rectification.<br>• Text editing, scene text removal, or text-to-image synthesis from scratch.<br>• Video text restoration (temporal consistency across frames). |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Tính độc lập của phần Mô tả bài toán (đáp ứng Mục I.1 & II.2 trong `LM-code_requirements.pdf`):** Người nghe chưa cần biết về Diffusion, ControlNet hay TESTR vẫn hiểu ngay: đầu vào là ảnh tự nhiên toàn cảnh bị mờ/nhiễu (không kèm nhãn chữ), đầu ra mong muốn là ảnh sắc nét toàn cảnh có chữ đọc chính xác như ảnh gốc.
- **Hai ràng buộc quan trọng cần nhấn mạnh:**
  1. **Blind / Complex Degradation:** Trong thực tế không biết trước kiểu mờ hay mức nhiễu. Trong benchmark chuẩn (`2506.09993v2.pdf`, Sec. 5.1, p. 9), suy thoái tổng hợp được mô phỏng bằng **Real-ESRGAN degradation pipeline** [82, 83] (blur, downsampling, noise, JPEG compression), còn suy thoái thực tế kiểm thử trên **Real-Text**.
  2. **Không có ground-truth text lúc suy luận (Inference):** Nếu biết trước nội dung chữ thì bài toán trở nên dễ hơn nhiều (cận trên `gt` trong Phụ lục B). TAIR thực tế yêu cầu mô hình tự khai thác thông tin từ ảnh $I_{LQ}$.
- **Phân biệt rõ Phạm vi (Scope):** Giúp hội đồng thấy nhóm xác định rạch ròi ranh giới giữa **TAIR** với **Document Dewarping**, **Cropped Text SR** và **Text Editing**.

---

# Part III. Các hướng tiếp cận & Phương pháp liên quan (Mục II.3)

## Slide 5. Related Work — Evolution of Image Restoration

### Slide Content

**Major Families of Image Restoration Methods**

| Paradigm | Core Idea | Representative Methods | Strengths | Limitations for TAIR |
|---|---|---|---|---|
| **CNN-based** | Local feature extraction & pixel-wise regression ($\ell_1 / \ell_2$) | SRCNN, EDSR [49] | High PSNR, fast, low distortion | Over-smoothed textures; fails to recover fine strokes under severe blur |
| **GAN-based** | Adversarial training for perceptual sharpness under blind degradation | ESRGAN [83], Real-ESRGAN [82] | Sharp edges, handles synthetic blind degradation | Training instability, mode collapse; hallucinates fake strokes in text regions |
| **Transformer-based** | Shifted-window self-attention for long-range dependencies | SwinIR [45] | Strong structural modeling & denoising | Lacks generative prior for heavy degradation; no explicit text supervision |
| **Diffusion-based** | Iterative denoising with pretrained T2I generative priors | SR3 [69], ResShift [95], StableSR [78], DiffBIR [51], SeeSR [86], SUPIR [94], FaithDiff [9] | Stable training, rich perceptual realism, strong generalization | **Severe text–image hallucination**: generates text-like artifacts instead of faithful characters |

**Key Diffusion Baselines & Why They Still Fail on Text (`2506.09993v2.pdf`, Sec. 5.2, p. 9):**

| Method | Conditioning / Guidance Mechanism | Core Limitation on Text Regions |
|---|---|---|
| **ResShift [95]** | Residual shifting Markov chain (few-step diffusion) | Weak semantic prior for severely degraded glyphs |
| **StableSR [78]** | Time-aware encoder + pretrained SD prior | Global visual prior without character-level constraint |
| **DiffBIR [51]** | Two-stage: SwinIR degradation removal → SD + ControlNet | No text spotting supervision; hallucinates distorted letters |
| **SeeSR [86]** | Semantic-aware tag prompt (DAPE) + SD | High-level object tags (*"sign", "building"*) miss exact spelling |
| **SUPIR [94]** | Scaled SDXL + LLaVA captions | Over-generative; worst text F1 due to heavy hallucination |
| **FaithDiff [9]** | Aligning diffusion features with MLLM features | Still lacks explicit character/polygon-level supervision |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Bố cục so sánh có hệ thống (`LM-code_requirements.pdf`, Mục II.3):** Dùng bảng so sánh làm nổi bật **ý tưởng chính — ưu điểm — hạn chế đối với TAIR** thay cho công thức dài dòng.
- **Lưu ý học thuật bám sát paper (`2506.09993v2.pdf`, Sec. 2 p. 3 & Sec. 5.2 p. 9):**
  - Trong **Section 2**, paper đối chiếu **GAN-based IR** (dễ mất ổn định, mode collapse) với **Diffusion-based IR** (ổn định hơn, khái quát tốt hơn nhờ iterative denoising, khởi đầu từ SR3 [69]).
  - Trong **Section 5.2**, paper đánh giá thực nghiệm 8 baselines: Real-ESRGAN, SwinIR, ResShift, StableSR, DiffBIR, SeeSR, SUPIR, FaithDiff (nhóm CNN như SRCNN/EDSR được bổ sung làm bối cảnh nền lịch sử).
- **Insight đắt giá về SeeSR & SUPIR:** Dù SeeSR có semantic tags và SUPIR có LLaVA caption, mô tả cấp cảnh (*"a street sign in front of a building"*) **không chứa chính xác từng ký tự** và không có giám sát cấp chữ → kết quả là SUPIR lại bị ảo giác nặng nhất và có điểm Text F1 **thấp nhất** trong mọi baseline!

---

## Slide 6. Related Work — Scene Text Spotting, Text SR & Research Gap

### Slide Content

**Scene Text Spotting (Detection + Recognition) in Natural Scenes**

![Visual illustration of Scene Text Spotting: Input Scene, Text Detection polygons, and Text Recognition strings](assets/text_spotting_visual.png)

*Nguồn ảnh minh họa: Xây dựng từ ảnh thật và kết quả phát hiện polygon trong Figure 3 (`2506.09993v2.pdf`, p. 4).*

| Related Area | Representative Works | Core Idea | Limitation for Full-Scene TAIR |
|---|---|---|---|
| **Scene Text Spotting** | TextBoxes [47], DBNet [48], CRNN [70], ASTER [71], **ABCNet v2** [56], **TESTR** [101], DeepSolo [92], **DG-Bridge Spotter** [31] | Polygon / Bezier curve + DETR-style Transformers to detect & recognize arbitrary-shaped text | Designed for recognition only (not image restoration); accuracy collapses under severe blur/noise |
| **Scene Text Super-Resolution (STISR)** | Dong et al. [15], TextSR [81], TextZoom [80], Xu et al. [88] | Super-resolve **cropped** low-resolution text patches with OCR supervision | Discards global scene context; typically trained from scratch without large generative priors |

**Bridging the Research Gap — Positioning TAIR** `[Paper — Sec. 1 & 3.1, p. 2–5]`

| Capability | Conventional IR | Cropped Text SR | **TAIR (Target)** |
|---|:---:|:---:|:---:|
| Full-scene restoration & global coherence | ✓ | ✗ (Patch-only) | **✓** |
| Pretrained large-scale generative prior | ✓ (Diffusion) | ✗ (Usually scratch) | **✓** |
| Explicit text-aware supervision | ✗ | ✓ | **✓** |
| Large-scale HQ + dense text dataset | ✗ (No text labels) | ✗ (Small/LQ) | **✓ (SA-Text)** |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Cách trình bày hình `text_spotting_visual.png`:** Người nghe nhìn 1 giây là hiểu ngay hai bước của Scene Text Spotting trên ảnh thật: **(1) Text Detection** khoanh khung đa giác (polygon) bao quanh các chữ nghiêng/khác cỡ (`WORKS`, `Powered by Yorkshire Bank`), **(2) Text Recognition** đọc từng vùng đó ra chuỗi ký tự.
- **Tiến hóa của Scene Text Spotting (`2506.09993v2.pdf`, Sec. 2, p. 3–4):**
  - *Thế hệ đầu (Two-stage):* Tách rời Detection (TextBoxes, DBNet) và Recognition (CRNN, ASTER).
  - *Thế hệ hiện đại (End-to-End Transformer):* Dùng **Bezier curve** (**ABCNet v2** [56]) hoặc **Polygon control points** + **DETR-style Transformer** (**TESTR** [101], DeepSolo [92], **DG-Bridge Spotter** [31]) để xử lý chữ cong, xoay tùy ý.
  - *Vai trò trong bài báo:* **DG-Bridge Spotter** dùng để tạo dữ liệu SA-Text; **TESTR** làm module đọc chữ bên trong TeReDiff, đồng thời cùng **ABCNet v2** làm hai bộ chấm điểm độc lập.
- **3 Khoảng trống nghiên cứu (Research Gaps) dẫn tới TAIR:**
  1. Mô hình IR toàn cảnh có prior mạnh nhưng **thiếu giám sát văn bản**.
  2. Mô hình Text SR có giám sát văn bản nhưng **chỉ chạy trên patch chữ cắt rời**, bỏ mất bối cảnh toàn cảnh và không dùng generative prior lớn.
  3. **Thiếu bộ dữ liệu** hội tụ đủ 3 điều kiện: ảnh HQ + nhãn chữ dày đặc + quy mô lớn.

---

# Part IV. Dữ liệu (Mục II.4)

## Slide 7. Benchmark Datasets: SA-Text & Real-Text

### Slide Content

**Why Existing Datasets Are Insufficient (`2506.09993v2.pdf`, Table 1, p. 5)**

| Task Family | Dataset | HQ Images | Text Annotations | # Images | Main Limitation for TAIR |
|---|---|:---:|:---:|---:|---|
| Text Spotting | COCOText [76], ICDAR15 [32], CTW1500 [96], TotalText [10] | ✗ | ✓ | 1,000–13,880 | Small scale and/or low image quality |
| Text Spotting | TextOCR [72] | ✗ | ✓ | 21,778 | Dense text but too low-res for IR training |
| Image Restoration | DIV2K [1], Flickr2K [49], LSDIR [44] | ✓ | ✗ | 800–84,991 | High quality but no text guarantee or text labels |
| **TAIR** | **SA-Text (Paper)** | **✓** | **✓** | **105,330** | Automated VLM labels; mostly English/Latin |

**Data Structure & Train / Dev / Test Splits (`2506.09993v2.pdf`, Sec. 3.2, 5.1, App. A & C)**

| Dataset Split | Size & Source | Input / Output Structure | Degradation Setup |
|---|---|---|---|
| **SA-Text Train** | ~100K crops (from 105,330 curated from **18.6%** of SA-1B [36]) | • **Input:** Synthetic LQ ($512\times 512\times 3$)<br>• **Output:** HQ ($512\times 512\times 3$) + Text instances $\{(d^{(i)}, r^{(i)})\}$ (16-pt polygon, $\le 25$ chars) | Real-ESRGAN blind degradation pipeline [82, 83] |
| **SA-Text Test** | **1,000** held-out crops (separate subset) | Same HQ–LQ pairs + verified polygon & transcription GT | **3 synthetic severity levels:** Level 1 (Mild), Level 2 (Moderate), Level 3 (Severe) |
| **Real-Text** | Real-world HR–LR pairs from **RealSR** [6] & **DRealSR** [85] | Real camera-captured LR input → HR GT + text labels via SA-Text pipeline | **Real-world optical/sensor degradation** (tests real generalization) |
| **Dev / Val Split** | *Not explicitly separated in paper* | **[Kế hoạch nhóm]:** Tách 5%–10% từ subset huấn luyện làm Dev set để chọn ngưỡng/cấu hình, tránh rò rỉ dữ liệu Test. | Match synthetic + real validation |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Trả lời trọn vẹn yêu cầu của Mục II.4 (`LM-code_requirements.pdf`, tr. 4):**
  - **Nguồn dữ liệu:** Ảnh gốc trích từ **SA-1B** (Segment Anything [36]: 11 triệu ảnh độ phân giải cao, trung bình $3300\times 4950$ px, cạnh ngắn downsample về $1500$ px). Chỉ mới xử lý **18.6%** SA-1B đã thu được **105,330** crop đạt chuẩn (Appendix A, p. 12) → khả năng mở rộng (scalability) rất cao.
  - **Cấu trúc Input/Output cụ thể của 1 mẫu dữ liệu:**
    - `I_HQ`: Ảnh sắc nét $512 \times 512 \times 3$.
    - `I_LQ`: Ảnh suy thoái $512 \times 512 \times 3$ (sinh tổng hợp bằng Real-ESRGAN trên SA-Text, hoặc chụp camera thật trên Real-Text).
    - `Annotations`: Danh sách text instances gồm đa giác $N=16$ điểm điều khiển và chuỗi ký tự tối đa $M=25$ ký tự (Appendix C, p. 14).
  - **Vì sao TextZoom [80] chưa đủ (Sec. 3.1, p. 4)?** Dù có chữ từ ảnh thực (RealSR/SR-RAW), TextZoom quy mô nhỏ, chỉ là patch cắt rời và gắn nhãn thủ công nên khó mở rộng.
  - **Cảnh báo nhầm lẫn khi trình bày:** Phân biệt rõ **3 mức độ sắc nét khi lọc dữ liệu** (Blur Filtering Levels 1–3, chỉ giữ Level 3 nét nhất) với **3 mức suy thoái khi kiểm thử SA-Text Test** (Degradation Levels 1–3, tăng dần độ mờ/nhiễu).

---

## Slide 8. SA-Text Automatic Curation Pipeline, Limitations & Vietnamese Opportunity

### Slide Content

**Fully Automatic 4-Stage Data Curation Pipeline (`2506.09993v2.pdf`, Sec. 3.1 & App. A)**

![SA-Text automatic data curation pipeline](assets/dataset_pipeline.png)

<details>
<summary>Editable Mermaid — SA-Text Curation Pipeline</summary>

```mermaid
flowchart TD
    A["SA-1B Source<br/>11M HR images (18.6% processed)"] --> B["Stage 1: Full-Image Detection<br/>DG-Bridge Spotter"]
    B --> C["Stage 2: 512×512 Patch Cropping & Re-Detection<br/>(Recover small missed text & split merged boxes)"]
    C --> D["Isolate Text Bounding Boxes"]
    D --> E["VLM 1: Qwen2.5-VL"]
    D --> F["VLM 2: OVIS2"]
    E --> G{"Stage 3: Exact Match?<br/>(Consensus Verification)"}
    F --> G
    G -->|No| H["Discard ambiguous / FP instances"]
    G -->|Yes| I["Stage 4: Blur Classification<br/>Qwen2.5-VL (3-level prompt)"]
    I -->|Level 1 / Level 2 Blurry| J["Discard Crop"]
    I -->|Level 3 Clearly Focused| K["SA-Text: 105,330 HQ Annotated Crops"]
```

</details>

**Data Limitations & Vietnamese Extension Plan (`LM-code_requirements.pdf`, Mục II.4 — Điểm cộng)**

| Known Data Challenges (SA-Text) | Planned Extension for Final Project **[Kế hoạch nhóm]** |
|---|---|
| 1. **Dual-VLM consensus ≠ 100% ground truth:** Both VLMs can share systematic errors, or strict filtering may drop hard/stylized text.<br>2. **Tiny & occluded text loss:** Still degraded heavily under 8× VAE spatial compression.<br>3. **Language bias:** Predominantly English / basic Latin ($M \le 25$); lacks diacritics. | **Pilot Vietnamese Scene Text Benchmark (`VN-TAIR-Mini`):**<br>• Curate ~100–300 HQ Vietnamese street-sign / storefront photos (from open datasets like **VinText** / **BKAI** or self-collected VN scenes) + apply Real-ESRGAN Lv1–3 degradation.<br>• Stress-test how restoration models handle **Vietnamese diacritics** (`ă, â, đ, ê, ô, ơ, ư` & tone marks — extremely prone to hallucination!). |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Giải thích mạch lạc 4 bước của Pipeline (`2506.09993v2.pdf`, Sec. 3.1 & App. A, p. 3–5, 12–13):**
  1. **Full-Image Detection:** Chạy **DG-Bridge Spotter** [31] trên ảnh gốc SA-1B độ phân giải lớn. Nhược điểm ở bước này là dễ bỏ sót chữ nhỏ (false negatives) và gộp sai nhiều từ liền kề.
  2. **Patch Cropping ($512\times 512$) & Re-detection:** Cắt các patch $512\times 512$ chứa trọn ít nhất 1 text instance rồi **chạy lại DG-Bridge Spotter** trên từng patch. Thu hẹp trường nhìn giúp tách đúng các cụm từ bị gộp sai và cứu lại các chữ nhỏ bị sót.
  3. **Dual-VLM Consensus Filtering:** Cắt riêng từng hộp chữ đưa qua **Qwen2.5-VL** [4] và **OVIS2** [57]. Chỉ giữ lại khi **hai mô hình đọc ra chuỗi giống hệt nhau** — lọc sạch cả lỗi nhận diện nhầm (false positives) lẫn chữ quá mờ/mơ hồ.
  4. **VLM 3-Level Sharpness Filtering:** Không dùng bộ lọc toàn cục như **Laplacian variance** vì SA-1B cố tình làm mờ cục bộ khuôn mặt và biển số xe để bảo vệ quyền riêng tư (Laplacian dễ bỏ lọt). Paper dùng Qwen2.5-VL phân loại 3 mức độ nét và **chỉ giữ Level 3** (*clearly focused*).
- **Điểm cộng từ dữ liệu tiếng Việt (`LM-code_requirements.pdf`, Mục I.2 & II.4):** Dấu phụ và dấu thanh tiếng Việt chỉ chiếm vài pixel — cực kỳ dễ bị diffusion xóa mất hoặc biến đổi (`PHỞ` ↔ `PHỐ`, `CƠM` ↔ `CÔM`), là phép thử giá trị cao cho hiện tượng text–image hallucination.

---

# Part V. Phương pháp tham khảo chính: TeReDiff

## Slide 9. Reference Method Overview — TeReDiff (Architecture, Training & Dynamic Prompting)

### Slide Content

**TeReDiff: Multi-Task Diffusion Framework for TAIR** `[Paper — Min et al., 2025, Sec. 4]`

![TeReDiff conceptual pipeline](assets/terediff_pipeline.png)

- **1. Three-Module Architecture:**
  - **Degradation Removal (`SwinIR` + Frozen `VAE`):** Lightly denoises $I_{LQ}$ into a cleaner conditioning signal.
  - **Diffusion Restoration (`Stable Diffusion 2.1` + `ControlNet`):** Iteratively restores the full scene guided by both the visual condition and text prompt.
  - **Integrated Text Spotting (`TESTR` on U-Net Features):** Extracts multi-scale features **directly from the U-Net decoder** instead of a separate ResNet backbone — diffusion features are already rich in text semantics (Appendix B, Table 6).
- **2. Three-Stage Training Intuition** *(no end-to-end joint training from scratch to protect pretrained priors)*:
  1. **Stage 1 — Restoration Warmup:** Train U-Net + ControlNet with ground-truth text prompts (Text-Spotting frozen).
  2. **Stage 2 — Text-Spotting Warmup:** Freeze Diffusion; train TESTR on U-Net decoder features.
  3. **Stage 3 — Joint Fine-Tuning:** Unfreeze both so text-spotting gradients flow back into U-Net, making internal diffusion features explicitly **text-aware**.
- **3. Dynamic Textual Prompting at Inference:** Recognized texts at denoising step $t$ are formatted into a caption prompt for step $t-1$, creating a **self-refining loop** as the image becomes clearer.

![Figure 6 — Dynamic textual prompt guidance refining LOUSS VUITTON into LOUIS VUITTON across denoising steps](assets/figure_6.png)

*Nguồn: Hình trên là sơ đồ luồng khái niệm của TeReDiff; Hình dưới là Figure 6 (`2506.09993v2.pdf`, p. 7) minh họa vòng lặp tự sửa prompt qua các bước khử nhiễu (`T=999` → `T=652` → `T=0`).*

> **Key Reference Takeaways from Paper (Motivation for Our Project):**
> - TeReDiff is the **first IR model to beat raw LQ** on real-world text recognition (**49.39%** vs. LQ **47.08%** & DiffBIR **39.27%** on Real-Text), while improving reference image fidelity (PSNR/SSIM/LPIPS/FID) and human preference (**98.5%** on text quality).
> - **However, a large gap to HQ Ground Truth remains** (**49.39%** vs. **74.50%** on Real-Text; **19.92%** vs. **75.90%** on SA-Text Level 3) — leaving clear room for analysis and improvement.

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Triết lý trình bày slide này (gọn, không công thức):** Đáp ứng đúng yêu cầu *"tránh dành quá nhiều slide để trình bày chi tiết một bài báo"* và *"ưu tiên sơ đồ kiến trúc thay vì đưa nhiều công thức"* (`LM-code_requirements.pdf`, tr. 4 & 6). Slide chỉ tập trung vào **3 ý tưởng kỹ thuật lớn nhất** của TeReDiff và dùng ngay **Figure 6** để chứng minh trực quan vòng lặp tự sửa (`LOUSS VUITTON` → `LOUIS VUITTON`).
- **Nếu giảng viên hỏi sâu về toán học, số liệu hay ablation của paper:** Tra cứu ngay **Phụ lục B** (đã lưu đầy đủ Eq. 1–4, trọng số loss $\lambda$, Table 2–6, Table 9–10 và giải thích trade-off Reference vs. No-Reference IQA).
- **Cầu nối mượt sang Part VI (Slide 10):** Kết thúc Slide 9 bằng nhận xét khoảng cách vẫn còn lớn giữa TeReDiff và HQ GT, đồng thời chi phí huấn luyện gốc rất nặng (4× H100, 300K steps) và chưa kiểm chứng trên tiếng Việt → dẫn tự nhiên vào kế hoạch đồ án thực tế của nhóm ở Slide 10!

---

# Part VI. Định hướng đồ án của nhóm: Phương pháp, Thực nghiệm & Phân tích (Mục II.5, II.6, II.7)

## Slide 10. Proposed Method & Baseline Plan for Final Project (Mục II.5)

### Slide Content

**Practical Two-Track Implementation Strategy** `[Kế hoạch dự kiến cho đồ án cuối kỳ]`

```mermaid
flowchart LR
    A["Degraded Scene Image<br/>(SA-Text / Real-Text / VN-TAIR-Mini)"] --> B["Track A: Controlled Benchmark<br/>Reproduce & Compare Baselines<br/>(LQ, SwinIR, Real-ESRGAN, DiffBIR, TeReDiff)"]
    A --> C["Track B: Lightweight Enhancement<br/>Confidence-Aware & Adaptive-Step Prompting<br/>/ External VLM-OCR Guided Restoration"]
    B --> D["Unified Quantitative,<br/>Qualitative & Error Analysis"]
    C --> D
```

**Planned Baselines & Proposed Direction (`LM-code_requirements.pdf`, Mục II.5):**

| Role | Model / Method | Family | Purpose in Comparison |
|---|---|---|---|
| **Lower Reference** | `Raw LQ Input` | — | Checks whether restoration **actually beats** raw degraded input on OCR |
| **Non-Diffusion Baselines** | `SwinIR` [45], `Real-ESRGAN` [82] | Transformer / GAN | Representative classical blind IR baselines |
| **Main Diffusion Baseline** | `DiffBIR` / `DiffBIR v2.1` [51] | Diffusion + ControlNet | Direct backbone of TeReDiff without text-aware supervision |
| **Reference TAIR Model** | `TeReDiff` (pretrained checkpoint) | Multi-Task Diffusion | Reference SOTA for text-aware restoration |
| **Proposed Variant *(Track B)*** | **Confidence-Aware / Adaptive-Step Prompting** (or External OCR/VLM-Guided DiffBIR) | Training-Free / Lightweight Inference | Mitigate early-step prompt error propagation, reduce per-step OCR overhead, and test transferability to **Vietnamese text** |

- **Why this design?** Training TeReDiff from scratch (300K iterations on 4× H100) is beyond course hardware. Reusing pretrained checkpoints for Track A guarantees fair comparison across paradigms, while Track B investigates **targeted, reproducible inference/prompting improvements** within academic GPU limits.

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Đáp ứng chính xác Mục I.3, II.5 và III.4 của `LM-code_requirements.pdf`:**
  - Yêu cầu nêu rõ: *"Không yêu cầu tự cài đặt toàn bộ mô hình từ đầu. Có thể sử dụng code có sẵn từ tài liệu tham khảo, các thư viện/framework hiện có, hoặc tự cài đặt. Tuy nhiên, nhóm phải hiểu phương pháp, giải thích các thành phần chính và **xác định ít nhất một baseline để so sánh**."*
- **Chiến lược thuyết phục hội đồng khi bị hỏi về tài nguyên GPU:**
  - Thẳng thắn nêu rõ giới hạn phần cứng (không train lại 300K steps trên 4× H100) và đưa ra lộ trình **2 nhánh (Tracks)** khả thi trên GPU phổ thông (Colab/Kaggle/Lab GPU):
    1. **Track A:** Tái hiện và đánh giá công bằng trên cùng bộ dữ liệu cho chuỗi baselines đại diện 3 họ (**SwinIR**, **Real-ESRGAN**, **DiffBIR/v2.1**, **TeReDiff**).
    2. **Track B (Đóng góp có kiểm chứng của nhóm):** Thử nghiệm cải tiến nhẹ ở pha suy luận — ví dụ **Confidence-Aware & Adaptive-Step Prompting** (chỉ cập nhật prompt khi độ tin cậy đủ cao/ổn định qua $k$ bước để giảm lan truyền lỗi và giảm độ trễ), và đối chiếu với **External OCR/VLM-Guided DiffBIR** (PaddleOCR / Qwen2.5-VL) đặc biệt trên tập ảnh **tiếng Việt**.

---

## Slide 11. Experimental & Evaluation Plan (Mục II.6)

### Slide Content

**Automated Evaluation Metrics Suite** `[Kế hoạch đánh giá cho đồ án cuối kỳ]`

| Evaluation Dimension | Metrics | What It Measures | Why We Select It |
|---|---|---|---|
| **Text Detection** | Precision, Recall, **F1-Score** ($\text{IoU} > 0.5$) | Whether text regions are localized without fake-text clutter | Captures hallucinated fake-text regions (low Precision) & missed blurry text (low Recall) |
| **End-to-End Text Recognition** | **E2E F1 (`None` & `Full`)** via **TESTR** & **ABCNet v2** | Joint localization + exact word accuracy (open-vocab vs. lexicon) | Standard TAIR benchmark; using 2 distinct spotters avoids evaluator bias |
| **Character Fidelity *(Group Addition)*** | **CER** (Character Error Rate), **NED** ($1 - \text{Normalized Edit Distance}$) | Fine-grained character & diacritic accuracy | Exact-match F1 gives 0 even if 1 letter/accent is wrong; CER/NED captures partial recovery & Vietnamese diacritics |
| **Image Fidelity (Ref)** | **PSNR**, **SSIM** | Pixel-level & structural fidelity to HQ ground truth | Verifies faithful reconstruction without structural drift |
| **Perceptual Quality (Ref)** | **LPIPS**, **DISTS**, **FID** | Deep perceptual & distributional similarity | Better reflects visual texture/structure alignment than PSNR |
| **No-Reference Quality** | **NIQE**, **MANIQA**, **MUSIQ**, **CLIPIQA** | Standalone sharpness/aesthetics without GT | Monitors the **NR-IQA vs. Hallucination trade-off** |

**Supplementary Human & VLM-as-a-Judge Evaluation Protocol (`LM-code_requirements.pdf`, Mục II.6):**

- **Why needed?** Off-the-shelf OCR fails on stylized/Vietnamese fonts, and NR-IQA often rewards sharp hallucinations.
- **Protocol:** Blind A/B pairwise comparison on 30–50 hard samples (SA-Text Lv3 + Real-Text + `VN-TAIR-Mini`).
- **3-Axis Rubric (1–5 scale / Win-Rate):** *(1) Text Legibility & Diacritic Faithfulness*, *(2) Absence of Hallucination*, *(3) Overall Visual Naturalness*.
- **VLM-as-a-Judge (Scalable check):** Prompt a strong VLM (e.g., Qwen2.5-VL / Gemini) with `(LQ, Restored, HQ GT)` using the exact rubric above and verify agreement against human ratings on a 20-image subset.

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Đáp ứng đủ 4 câu hỏi bắt buộc của Mục II.6 (`LM-code_requirements.pdf`, tr. 5):**
  1. *Các độ đo phổ biến là gì?* → Nhóm Detection (P/R/F1), Recognition (E2E None/Full), Reference IQA (PSNR/SSIM/LPIPS/DISTS/FID), No-Reference IQA (NIQE/MANIQA/MUSIQ/CLIPIQA).
  2. *Mỗi độ đo phản ánh khía cạnh nào?* → Giải thích ngắn gọn: `IoU > 0.5`, `None` là khớp chính xác không từ điển (open-vocab), `Full` là so khớp gần nhất trong từ điển GT.
  3. *Nhóm dự kiến dùng những độ đo nào và tại sao?* → Giữ đủ bộ độ đo chuẩn để so sánh công bằng với paper, **đồng thời bổ sung CER / NED** — điểm cộng rất mạnh vì E2E exact match là 0/1 quá cứng (sai 1 dấu tiếng Việt như `PHỞ` → `PHỔ` bị tính 0 điểm giống hệt ảnh hỏng hoàn toàn).
  4. *Human / VLM-as-a-judge:* Mô tả rõ quy trình blind A/B, kích thước mẫu và rubric 3 tiêu chí theo đúng yêu cầu của đề bài.

---

## Slide 12. Planned Quantitative & Qualitative Result Analysis (Mục II.7)

### Slide Content

**Structured Analysis Plan for Final Report (`LM-code_requirements.pdf`, Mục II.7 & III.6)**

> *Core Principle: Never stop at reporting score tables — every quantitative table must be paired with causal explanation, ablations, and qualitative error analysis.*

**1. Planned Quantitative Analysis (Phân tích định lượng):**

| Analysis Experiment | Comparison Axes | Research Question Answered |
|---|---|---|
| **Main Benchmark Comparison** | `LQ` vs. `SwinIR` vs. `Real-ESRGAN` vs. `DiffBIR/v2.1` vs. `TeReDiff` vs. `Proposed` | Which method lifts text recognition **above raw LQ** without sacrificing visual fidelity? |
| **Degradation Sensitivity** | SA-Text Level 1 → Level 2 → Level 3 & Real-Text | How rapidly does each model collapse under severe blur/noise and real-world domain shift? |
| **Ablation Study** | Prompting (`Null` vs. `Pred` vs. `Conf-Filtered` vs. `GT`), Prompt Style (`Tag` vs. `Caption`), Update Interval ($k$ steps) | Which factor drives accuracy gains vs. inference latency trade-off? |
| **Efficiency Profiling** | Inference latency / image (sec), peak VRAM (GB), sampling steps | What is the real computational cost of per-step text spotting + re-encoding? |

**2. Planned Qualitative & Error Analysis Taxonomy (Phân tích định tính & Phân loại lỗi):**

| Error Category | Diagnostic Pattern | Hypothesized Root Cause |
|---|---|---|
| **E1. Text–Image Hallucination** | Sharp, clean-looking but wrong letters (`B`→`8`, `E`→`F`) | Over-dominant diffusion prior overriding weak LQ cues |
| **E2. Small / Dense Text Collapse** | Tiny text (<15–20 px) disappears or melts into texture | 8× VAE spatial compression ($512 \to 64$ latent) erases stroke geometry |
| **E3. Prompt Error Propagation** | Early misread at high noise $t$ locks wrong spelling until $t=0$ | Unfiltered noisy predictions fed back into cross-attention |
| **E4. Complex Geometry & Clutter** | Strongly curved, vertical, occluded, or reflective signs | Attention confusion & detector misses |
| **E5. Vietnamese Diacritic Loss** | Correct base letters but missing/swapped accents (`Đ`→`D`, `Ớ`→`O`) | English/Latin-only prior & tiny pixel footprint of diacritics |

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Tại sao slide này rất quan trọng trong buổi seminar?**
  - `LM-code_requirements.pdf` (Mục II.7 tr. 5 & Mục III.6 tr. 8–9) nhấn mạnh: *"Trọng tâm của báo cáo là thực nghiệm và phân tích, không phải chỉ tóm tắt tài liệu tham khảo"* và *"Không nên chỉ báo cáo một bảng điểm số mà không có phân tích."*
  - Việc đề xuất sẵn **4 trục định lượng** (có bổ sung **Efficiency Profiling** — đo thời gian suy luận/VRAM, điểm mà bài báo gốc chưa báo cáo) và **5 nhóm lỗi định tính (E1–E5)** cho thấy nhóm đã thiết kế sẵn khung phân tích bài bản trước khi chạy thực nghiệm.
- **Mẹo trình bày:** Nói ngắn gọn cách nhóm sẽ trực quan hóa kết quả ở báo cáo cuối kỳ: ảnh toàn cảnh + phóng to vùng chữ (side-by-side zoom-in) + chuỗi OCR đọc được của từng mô hình cho cả **Success Cases** và **Failure Cases**.

---

# Part VII. Hạn chế & Hướng phát triển (Mục II.8)

## Slide 13. Critical Limitations, Future Directions & Execution Timeline (Mục II.8)

### Slide Content

**Key Limitations Identified from Paper & Literature Survey (`2506.09993v2.pdf`, Sec. 6 & Critical Review)**

- **Small text & severe degradation:** 8× VAE downsampling ($512\to 64$ latent) causes severe detail loss on tiny glyphs.
- **Cluttered scenes & complex layouts:** Dense, curved, or heavily occluded text still degrades detection recall.
- **Prompt error propagation & missing layout cues:** Noisy early predictions can mislead denoising; predicted polygons $d^{(i)}$ are not used spatially in the prompt.
- **High computational overhead:** 300K training iterations on 4× H100 and running text spotting + text encoding at all 50 inference steps without reported latency.
- **Language bias:** Primarily English/Latin ($M \le 25$ chars); untested on diacritic languages like Vietnamese.

**Grounded Future Research Directions (`LM-code_requirements.pdf`, Mục II.8):**

| Axis | Proposed Direction | Core Idea |
|---|---|---|
| **Vietnamese / Multilingual** | **Vietnamese TAIR (`VN-Text`)** | Curate diacritic-rich VN scene text & adapt character vocabulary / tokenizer |
| **Prompting & Robustness** | **Confidence-Aware Prompting** | Filter prompts by confidence & cross-step consistency to curb error propagation |
| **Architecture** | **Spatial-Aware Conditioning** | Inject polygon locations $d^{(i)}$ (regional cross-attention / layout control) so each word guides its exact region |
| **Inference Efficiency** | **Adaptive-Step Prompting** | Run text spotting only at key denoising milestones (e.g., every 5–10 steps) instead of all 50 steps |
| **Training Supervision** | **Character / OCR Perceptual Loss** | Add direct character-level supervision on decoded text regions |
| **Evaluation** | **Hallucination-Aware Metrics** | Pair CER/NED and diacritic accuracy with FID/LPIPS to detect plausible fake text |

**Execution Timeline (Seminar → Final ACL Short Paper):**
> `1. Seminar (Done)` → `2. Code & Data Setup (SA-Text / Real-Text / VN-TAIR-Mini)` → `3. Baseline Evaluation` → `4. Lightweight Enhancement & Ablations` → `5. Quantitative + Error Analysis` → `6. ACL Short Paper (≤ 4 pages, English PDF + Code/Data Drive Link)`

### Giải thích kỹ thuật & Ghi chú thuyết trình

- **Phân biệt rõ hạn chế tác giả tự thừa nhận vs. nhận xét phản biện của nhóm:**
  - Hai hạn chế đầu (chữ nhỏ, bối cảnh rối) được tác giả nêu ở **Sec. 6 (p. 11)**; các hạn chế còn lại (lan truyền lỗi prompt, chưa tận dụng tọa độ đa giác trong prompt, chi phí suy luận 50 bước chưa báo cáo latency, thiên lệch tiếng Anh/chưa có dấu tiếng Việt) là **phân tích phản biện của nhóm**.
  - Thêm một điểm phản biện sắc bén có thể nói miệng nếu giảng viên hỏi: *So sánh baseline trong paper chưa kiểm soát hoàn toàn dữ liệu huấn luyện* (TeReDiff train trên SA-Text, còn DiffBIR/SeeSR dùng checkpoint gốc chưa fine-tune trên SA-Text).
- **Lộ trình cuối slide:** Tóm gọn toàn bộ tiến độ sang báo cáo cuối kỳ chuẩn **ACL Short Paper (tiếng Anh, tối đa 4 trang chính)** chỉ trong 1 dòng thanh tiến trình gọn gàng, không tốn thêm slide riêng.

---

# Kết thúc

## Slide 14. References & Source Attribution (Mục II.9)

### Slide Content

**Core Reference Paper**

- **[Main]** J. Min, J. H. Kim, P. H. Cho, J. Lee, J. Park, M. Park, S. Kim, H. Park, and S. Kim. *Text-Aware Image Restoration with Diffusion Models*. arXiv:2506.09993v2, Jul 2025. Project page: `https://cvlab-kaist.github.io/TAIR/`

**Key Cited Works (from `2506.09993v2.pdf`, References pp. 22–28)**

- **Image Restoration & Diffusion:** Ho et al. (DDPM, NeurIPS 2020) [25]; Rombach et al. (LDM / Stable Diffusion, CVPR 2022) [67]; Zhang et al. (ControlNet, ICCV 2023) [99]; Saharia et al. (SR3, TPAMI 2022) [69]; Wang et al. (Real-ESRGAN, ICCVW 2021) [82]; Liang et al. (SwinIR, ICCVW 2021) [45]; Yue et al. (ResShift, NeurIPS 2023) [95]; Wang et al. (StableSR, IJCV 2024) [78]; Lin et al. (DiffBIR, ECCV 2024) [51]; Wu et al. (SeeSR, CVPR 2024) [86]; Yu et al. (SUPIR, CVPR 2024) [94]; Chen et al. (FaithDiff, arXiv 2024) [9].
- **Scene Text Spotting & Text SR:** Liu et al. (ABCNet v2, TPAMI 2021) [56]; Zhang et al. (TESTR, CVPR 2022) [101]; Huang et al. (DG-Bridge Spotter, CVPR 2024) [31]; Zhu et al. (Deformable DETR, 2020) [104]; Wang et al. (TextSR, 2019; TextZoom, ECCV 2020) [81, 80].
- **Datasets & VLMs:** Kirillov et al. (Segment Anything / SA-1B, ICCV 2023) [36]; Bai et al. (Qwen2.5-VL, arXiv 2025) [4]; Lu et al. (OVIS2, arXiv 2024) [57]; Liu et al. (LLaVA, NeurIPS 2023) [52]; Cai et al. (RealSR, ICCV 2019) [6]; Wei et al. (DRealSR, ECCV 2020) [85]; Singh et al. (TextOCR, CVPR 2021) [72]; Li et al. (LSDIR, CVPR 2023) [44].

**Source Attribution for All Figures in Deck (Đáp ứng Mục II.9 & III.3):**

| Asset in `assets/` | Slide | Exact Source |
|---|---:|---|
| `figure_4.png` | 2 | Extracted directly from Min et al., `2506.09993v2.pdf`, Figure 4 (p. 5) |
| `figure_1.png` | 3 | Extracted directly from Min et al., `2506.09993v2.pdf`, Figure 1 (p. 1) |
| `problem_example.png` | 4 | Composed from real LQ & HQ (GT) scene crops in `2506.09993v2.pdf`, Figure 8 (p. 17) |
| `text_spotting_visual.png` | 6 | Composed from real scene image & polygon detections in `2506.09993v2.pdf`, Figure 3 (p. 4) |
| `dataset_pipeline.png` | 8 | Conceptual workflow diagram of SA-Text 4-stage pipeline (`2506.09993v2.pdf`, Sec. 3.1) |
| `terediff_pipeline.png` | 9 | Conceptual workflow diagram of TeReDiff (`2506.09993v2.pdf`, Sec. 4) |
| `figure_6.png` | 9 | Extracted directly from Min et al., `2506.09993v2.pdf`, Figure 6 (p. 7) |

---

# Phụ lục cho người thuyết trình (Không tính vào 14 slides)

## Phụ lục A. Bảng Đối chiếu với Yêu cầu Seminar (`LM-code_requirements.pdf`, Phần II)

| Mục yêu cầu (Phần II) | Yêu cầu chi tiết | Mức độ đáp ứng trong tài liệu này | Ghi chú |
|---|---|---:|---|
| **Giới hạn số slide** | Không quá 20 slides (gồm Title & References) | **Đạt (14 slides)** | Gọn, thoáng, không quá tải chi tiết paper |
| **II.1 Giới thiệu & động lực** | Bối cảnh, tầm quan trọng, ứng dụng thực tế, hình ảnh trực quan | **Đạt (Slides 2–3)** | Dùng ảnh thật `figure_4.png` & `figure_1.png`, bỏ flow chữ gây hiểu nhầm |
| **II.2 Mô tả bài toán** | Phát biểu, phạm vi, input/output + ràng buộc, ví dụ cụ thể, hình minh họa độc lập | **Đạt (Slide 4)** | Dùng ảnh thật `problem_example.png` (`LQ → TAIR → HQ`), không lộ tên mô hình |
| **II.3 Phương pháp liên quan** | Ý tưởng chính, so sánh khác biệt, ưu/nhược điểm, sơ đồ/bảng | **Đạt (Slides 5–6)** | Bảng so sánh 4 họ IR + ảnh thật `text_spotting_visual.png` + 3 Research Gaps |
| **II.4 Dữ liệu** | Nguồn, quy mô, đặc điểm, cấu trúc I/O, chia tập, hạn chế, **tiếng Việt (điểm cộng)** | **Đạt (Slides 7–8)** | SA-Text/Real-Text, `dataset_pipeline.png` & kế hoạch `VN-TAIR-Mini` |
| **II.5 Mô hình/phương pháp dự kiến** | Hiểu phương pháp tham khảo, chọn hướng cài đặt, **xác định ≥ 1 baseline** | **Đạt (Slides 9–10)** | Tổng quan TeReDiff (không công thức) + kế hoạch 2-Track & 4+ baselines |
| **II.6 Kế hoạch thực nghiệm & đánh giá** | Độ đo tự động, giải thích ý nghĩa, lý do chọn, mô hình so sánh, Human/VLM-as-a-judge | **Đạt (Slide 11)** | Bộ độ đo chuẩn + bổ sung CER/NED + Blind A/B & VLM-as-a-judge |
| **II.7 Kế hoạch phân tích kết quả** | Cả **định lượng** (so sánh, ablation) và **định tính** (error analysis, trường hợp khó) | **Đạt (Slide 12)** | 4 trục định lượng (kèm latency/VRAM) & 5 nhóm lỗi (E1–E5) |
| **II.8 Hướng phát triển** | Có cơ sở từ khảo sát: dữ liệu, mô hình, huấn luyện/suy luận, đánh giá, tiếng Việt | **Đạt (Slide 13)** | 5 hạn chế phản biện + 6 hướng phát triển + timeline thực hiện |
| **II.9 Tài liệu tham khảo** | Liệt kê đầy đủ bài báo, dataset, mã nguồn; ghi rõ nguồn hình/bảng | **Đạt (Slide 14)** | Trích dẫn đầy đủ & bảng ghi nguồn 7/7 hình ảnh |

---

## Phụ lục B. Cẩm nang Toán học & Số liệu Chi tiết của Paper (Chỉ dùng cho Q&A — Không đưa lên Slide)

### B.1. Chi tiết Kiến trúc & Phương trình Loss của TeReDiff (`2506.09993v2.pdf`, Sec. 4 & App. C)

1. **Kích thước Tensor chính xác (App. C, p. 14):**
   - Ảnh đầu vào/đầu ra: $I_{LQ}, I_{HQ} \in \mathbb{R}^{512\times 512\times 3}$.
   - Latent qua VAE (8× downsampling): $z_0 = \operatorname{VAE}_{\text{enc}}(I_{HQ}) \in \mathbb{R}^{64\times 64\times 4}$, nhiễu hóa: $z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon$.
   - Điều kiện ControlNet: $c = \operatorname{VAE}_{\text{enc}}(\operatorname{SwinIR}(I_{LQ})) \in \mathbb{R}^{64\times 64\times 4}$, ghép kênh: $c_t = \operatorname{concat}(z_t, c) \in \mathbb{R}^{64\times 64\times 8}$.
   - Prompt embedding: $p_t \in \mathbb{R}^{77\times 1024}$ với mẫu câu (`cap`): *"A realistic scene where the texts 'text1', 'text2', ... appear clearly on signs, boards, buildings, or other objects."*
   - Đặc trưng U-Net gửi sang TESTR: lấy từ 4 khối decoder của U-Net → chiếu qua Conv về $D=256$ → ghép chuỗi $F \in \mathbb{R}^{9472\times 256}$ → Encoder dùng Deformable Attention [104] → 2 Decoder với $Q=100$ queries → dự đoán đa giác $N=16$ điểm và chuỗi $M=25$ ký tự (lọc ngưỡng tin cậy $T=0.5$).
2. **Diffusion Loss — Stage 1 (Eq. 1, p. 8):**
   $$\mathcal{L}_{\text{diff}} = \mathbb{E}_{z_0, t, p_t, c_t, \epsilon \sim \mathcal{N}(0, I)}\!\left[\left\|\epsilon - \epsilon_\theta(z_t, t, p_t, c_t)\right\|_2^2\right]$$
3. **Text-Spotting Losses — Stage 2 (Eq. 2–3, p. 8 & App. C, p. 15):**
   - Ghép cặp hai phía bằng **thuật toán Hungarian** $\sigma$:
     $$\mathcal{L}_{\text{enc}} = \sum_m \left(\lambda_{\text{cls}}\mathcal{L}_{\text{cls}}^{(m)} + \lambda_{\text{box}}\mathcal{L}_{\text{box}}^{(m)} + \lambda_{\text{gIoU}}\mathcal{L}_{\text{gIoU}}^{(m)}\right), \qquad \mathcal{L}_{\text{dec}} = \sum_n \left(\lambda_{\text{cls}}\mathcal{L}_{\text{cls}}^{(n)} + \lambda_{\text{poly}}\mathcal{L}_{\text{poly}}^{(n)} + \lambda_{\text{char}}\mathcal{L}_{\text{char}}^{(n)}\right)$$
   - Trong đó: $\mathcal{L}_{\text{cls}}$ là Focal Loss ($\lambda_{\text{cls}}=2.0$), $\mathcal{L}_{\text{box}}/\mathcal{L}_{\text{poly}}$ là $\ell_1$ regression ($\lambda_{\text{coord}}=5.0$), $\mathcal{L}_{\text{gIoU}}$ là Generalized IoU ($\lambda_{\text{gIoU}}=2.0$), $\mathcal{L}_{\text{char}}$ là Cross-Entropy trên 25 vị trí ký tự ($\lambda_{\text{char}}=4.0$).
4. **Joint Multi-Task Loss — Stage 3 (Eq. 4, p. 8):**
   $$\mathcal{L} = \mathcal{L}_{\text{diff}} + \lambda\left(\mathcal{L}_{\text{enc}} + \mathcal{L}_{\text{dec}}\right), \qquad \lambda = 0.01$$
5. **Cấu hình huấn luyện gốc (App. C, p. 14–15):** AdamW; 4× NVIDIA H100; batch size 32/GPU (global 128); 100K iterations mỗi giai đoạn (tổng 300K); $\text{LR}=10^{-4}$ (Stage 1–2) và $10^{-5}$ (Stage 3); 50 bước suy luận.

### B.2. Bảng Số liệu Thực nghiệm Tham chiếu từ Paper (`2506.09993v2.pdf`, Tables 2–6, 9, 10)

**1. Chứng minh Đặc trưng Diffusion > ResNet-50 cho Text Spotting (Table 6, p. 12 — TESTR from scratch, $t=0$):**

| Data Size | Backbone | Det F1 (↑) | E2E None (↑) | E2E Full (↑) |
|---|---|---:|---:|---:|
| 20K | ResNet-50 | 71.31 | 1.81 | 1.96 |
| 20K | **Stable Diffusion 2.1** | **82.02** | **27.42** | **43.87** |
| 100K | ResNet-50 | 78.64 | 17.03 | 28.70 |
| 100K | **Stable Diffusion 2.1** | **83.30** | **32.29** | **45.77** |

**2. SA-Text Test (Table 2, p. 7 — TESTR E2E None / Full) & Real-Text (Table 3, p. 8):**

| Method | SA-Text Lv1 (TESTR None) | SA-Text Lv2 (TESTR None) | SA-Text Lv3 (TESTR None) | Real-Text (ABCNet None) | Real-Text (TESTR None / Full) |
|---|---:|---:|---:|---:|---:|
| *HQ (GT)* | *75.90* | *75.90* | *75.90* | *72.06* | *74.50 / 81.72* |
| LQ Input | 25.93 | 20.49 | 12.52 | 42.64 | 47.08 / 55.11 |
| Real-ESRGAN [82] | 22.90 | 19.29 | 12.13 | 35.30 | 38.16 / 42.36 |
| SwinIR [45] | 25.50 | 19.07 | 11.85 | 38.39 | 39.97 / 44.56 |
| ResShift [95] | 22.39 | 17.26 | 9.89 | 30.95 | 35.31 / 39.99 |
| StableSR [78] | 24.02 | 20.06 | 13.65 | 41.23 | 42.53 / 49.39 |
| DiffBIR [51] | 25.51 | 21.64 | 15.61 | 33.75 | 39.27 / 46.11 |
| SeeSR [86] | 23.31 | 21.83 | 14.93 | 37.11 | 40.34 / 46.54 |
| SUPIR [94] | 17.44 | 15.50 | 11.21 | 22.29 | 27.25 / 30.59 |
| FaithDiff [9] | 22.50 | 20.98 | 15.40 | 38.81 | 41.64 / 47.97 |
| **TeReDiff (Paper)** | **28.19** | **26.39** | **19.92** | **48.39** | **49.39 / 56.45** |

**3. Image Quality Trade-off (Table 4, p. 9):**
- **Reference-based (TeReDiff thắng tuyệt đối cả 5 chỉ số):** Real-Text PSNR **23.37** (vs 23.00), SSIM **0.7849** (vs 0.6516), LPIPS **0.2848** (vs 0.4108), DISTS **0.2386** (vs 0.2925), FID **68.94** (vs 87.46).
- **No-Reference (DiffBIR cao hơn nhẹ):** NIQE 7.054 vs 7.643, MANIQA 0.6147 vs 0.5637, MUSIQ 66.84 vs 62.02, CLIPIQA 0.5679 vs 0.4545 — do NR-IQA thường chấm cao các nét sắc giả tạo bị hallucinate.
- **User Study (Table 10, p. 16 — 21 người × 10 ảnh):** TeReDiff thắng DiffBIR **98.5%** về chất lượng chữ và **89.0%** về chất lượng ảnh tổng thể.

**4. Ablation chính (Table 5 & Table 9, pp. 10, 16 — TESTR E2E None / Full):**
- `Stage1_null` → `Stage3_null` tăng đều trên mọi tập (SA-Text Lv2: `21.24 / 29.79` → `23.46 / 32.72`; Real-Text: `44.11 / 50.70` → `46.09 / 52.78`), chứng minh gradient Stage 3 tự nó đã nâng cấp U-Net ngay cả khi không dùng prompt.
- `Stage3_pr` (`26.39 / 35.13` trên Lv2) vượt `Stage1_pr` dùng LLaVA (`24.76 / 31.70`), nhưng vẫn còn cách `Stage3_gt` (`33.31 / 43.40`) → độ chính xác của prompt nhận diện là nút thắt cổ chai chính.
- Prompt dạng câu (`Pred_cap`: `26.39 / 35.13`) nhận diện chữ tốt hơn dạng tag (`Pred_tag`: `24.26 / 31.94`).

---

## Phụ lục C. Phân bổ Thời gian Thuyết trình, Q&A Cheat Sheet & Checklist

### C.1. Phân bổ Thời gian Dự kiến (~14–15 phút cho 14 slides)

| Slide | Chủ đề | Thời lượng | Ghi chú trọng tâm |
|---:|---|---:|---|
| 1 | Title | 15s | Giới thiệu tên đề tài, paper gốc & phạm vi seminar |
| 2 | Motivation & Applications | 50s | Ảnh thật `figure_4.png` + tại sao sai 1 ký tự gây mất ngữ nghĩa |
| 3 | Text–Image Hallucination | 1m 15s | Phân tích trực quan trên `figure_1.png` + nghịch lý IR < LQ trên Real-Text |
| 4 | Problem Definition, Scope & I/O | 1m 05s | Minh họa `problem_example.png` (`Embratel`), ràng buộc & In/Out-of-scope |
| 5 | Related Work — Image Restoration | 1m 15s | Bảng so sánh 4 họ IR & lý do Diffusion baselines vẫn hỏng chữ |
| 6 | Related Work — Text Spotting & Gap | 1m 05s | Giải thích `text_spotting_visual.png` + Text SR → 3 Research Gaps |
| 7 | SA-Text & Real-Text Datasets | 1m 00s | Table 1, cấu trúc I/O & chia tập Train/Dev/Test |
| 8 | Curation Pipeline & VN Opportunity | 1m 15s | 4 bước lọc `dataset_pipeline.png` + cơ hội tập tiếng Việt `VN-TAIR-Mini` |
| 9 | Reference Method — TeReDiff | 1m 45s | 3 modules (`terediff_pipeline.png`), 3-stage intuition, `figure_6.png` & Takeaways |
| 10 | Proposed Method & Baselines | 1m 10s | Kế hoạch 2-Track thực tế & danh sách Baselines so sánh |
| 11 | Experimental & Evaluation Plan | 1m 00s | Bộ độ đo tự động (+ CER/NED) & Human/VLM-as-a-judge |
| 12 | Quantitative & Qualitative Analysis Plan | 1m 00s | 4 trục định lượng (kèm latency/VRAM) & 5 nhóm lỗi (E1–E5) |
| 13 | Limitations, Future Directions & Timeline | 1m 00s | Hạn chế phản biện, 6 hướng phát triển (gồm tiếng Việt) & lộ trình |
| 14 | References & Source Attribution | 15s | Chốt bài & mở phần Q&A |
| | **Tổng cộng** | **~14 phút 10 giây** | *Nhịp trình bày rất đẹp, dư thời gian cho phần hỏi đáp Q&A.* |

### C.2. Cẩm nang Trả lời Câu hỏi Phản biện (Q&A Cheat Sheet)

1. **Q: Tại sao các mô hình Diffusion IR mạnh (DiffBIR, SUPIR, SeeSR) lại làm điểm OCR thấp hơn cả ảnh mờ LQ?**
   - **A:** Vì chúng tối ưu tính chân thực thị giác nhờ generative prior mà không có text supervision; khi gặp nét chữ mờ, chúng "bịa" ra các nét trông sắc nhưng sai ký tự (*text–image hallucination*). Trên Real-Text (Table 3), mọi baseline đều giảm dưới 47.08% của LQ, riêng SUPIR tụt xuống 27.25%.
2. **Q: TeReDiff khác gì với việc chạy một bộ OCR rời trên ảnh LQ rồi đưa chữ vào làm prompt cho DiffBIR?**
   - **A:** Khác ở 3 điểm cốt lõi: (i) Chạy OCR rời trên ảnh LQ mờ nặng rất kém, còn TeReDiff chạy text spotting **trên đặc trưng U-Net** (Table 6 chứng minh mạnh hơn hẳn ResNet-50); (ii) **Joint training ở Stage 3** truyền gradient từ text spotting ngược vào U-Net, giúp ngay cả khi không dùng prompt (`Stage3_null`) vẫn vượt `Stage1_null`; (iii) **Dynamic prompting** cập nhật prompt liên tục qua 50 bước để tự sửa lỗi ban đầu (`figure_6.png`).
3. **Q: Đánh giá TeReDiff bằng TESTR có bị thiên vị vì bên trong TeReDiff cũng dùng kiến trúc TESTR không?**
   - **A:** Paper đã kiểm chứng bằng một bộ đánh giá thứ hai hoàn toàn khác kiến trúc là **ABCNet v2** (Bezier curve + CNN). Kết quả trên ABCNet v2 hoàn toàn nhất quán (Real-Text E2E None: TeReDiff **48.39%** vs DiffBIR **33.75%** vs LQ **42.64%**).
4. **Q: Tại sao điểm NIQE, MANIQA, MUSIQ, CLIPIQA (no-reference) của TeReDiff lại thấp hơn DiffBIR?**
   - **A:** Các chỉ số NR-IQA không so với ảnh gốc (GT), nên thường thưởng điểm cao cho kết cấu sắc nét giả tạo dù bị hallucinate. Ngược lại, trên **cả 5 chỉ số có tham chiếu** (PSNR, SSIM, LPIPS, DISTS, FID — Table 4) và **User Study** (89% chọn ảnh tổng thể, 98.5% chọn chất lượng chữ — Table 10), TeReDiff đều vượt trội.
5. **Q: Tại sao xây dựng SA-Text không dùng bộ lọc Laplacian để lọc ảnh mờ mà phải chạy Qwen2.5-VL?**
   - **A:** Vì ảnh SA-1B có nhiều vùng bị **cố tình làm mờ cục bộ** (khuôn mặt, biển số xe để bảo vệ riêng tư) hoặc chữ nền out-of-focus. Bộ đo phương sai toàn cục như Laplacian dễ cho điểm cao sai lệch nếu phần còn lại sắc nét; VLM phân loại 3 mức nhận diện tốt độ nét cục bộ (Sec. 3.1 & App. A).
6. **Q: Nếu ở timestep đầu ($T=999$) text-spotting nhận diện sai hoàn toàn, liệu có gây lan truyền lỗi (error propagation) không?**
   - **A:** Có khả năng xảy ra — đây chính là hạn chế kiến trúc nhóm chỉ ra ở Slide 13. Dù Figure 6 cho thấy mô hình có thể tự sửa (`LOUSS` → `LOUIS`), paper chưa có cơ chế lọc độ tin cậy. Đó là lý do nhóm đề xuất **Confidence-Aware Prompting** ở Track B.
7. **Q: Nhóm có train lại toàn bộ TeReDiff (4× H100, 300K iterations) trong đồ án cuối kỳ không?**
   - **A:** Không thực tế với tài nguyên sinh viên và `LM-code_requirements.pdf` cũng không yêu cầu train lại từ đầu. Nhóm sẽ kế thừa pretrained checkpoints/code để so sánh công bằng với chuỗi baselines (`LQ`, `SwinIR`, `Real-ESRGAN`, `DiffBIR/v2.1`), tập trung thử nghiệm cải tiến nhẹ ở pha suy luận (confidence/adaptive prompting), đánh giá thêm **CER/NED** và mở rộng trên **ảnh biển hiệu tiếng Việt có dấu**.
8. **Q: Tại sao nhóm đề xuất bổ sung thêm CER / NED và tập tiếng Việt `VN-TAIR-Mini`?**
   - **A:** (i) E2E F1 (`None`) chấm 0/1 theo khớp tuyệt đối cả từ nên không phân biệt được sai 1 dấu/1 ký tự với hỏng hoàn toàn — CER/NED khắc phục điều này; (ii) Tiếng Việt có dấu phụ/dấu thanh rất nhỏ, là phép thử khắc nghiệt nhất cho text–image hallucination, đồng thời đáp ứng định hướng khuyến khích dữ liệu tiếng Việt của môn học.

### C.3. Checklist Chuẩn bị Trước Buổi Thuyết trình

- [ ] Nắm chắc 2 mục tiêu của TAIR (**Visual Fidelity** vs. **Textual Fidelity**) và ranh giới **In-scope / Out-of-scope**.
- [ ] Giải thích trôi chảy cơ chế **Text–Image Hallucination** trực tiếp trên `figure_1.png` và nghịch lý `IR < LQ` trên Real-Text.
- [ ] Phân biệt rõ 4 họ Image Restoration, Scene Text Spotting (`text_spotting_visual.png`) và Cropped Text SR.
- [ ] Trình bày mạch lạc 4 bước xây dựng **SA-Text** (`dataset_pipeline.png`), lý do dùng Re-detection, Dual-VLM, và VLM 3-level blur filtering.
- [ ] Giải thích rõ 3 module của **TeReDiff** (`terediff_pipeline.png`), ý tưởng 3-Stage Training và vòng lặp tự sửa **Dynamic Prompting** (`figure_6.png`).
- [ ] Ôn nhanh **Phụ lục B** (Eq. 1–4 & Tables 2–10) phòng trường hợp giảng viên hỏi sâu về toán học hay số liệu bài báo gốc.
- [ ] Trình bày tự tin **Kế hoạch 2-Track**, **danh sách Baselines**, **bộ độ đo (+ CER/NED + Human/VLM-as-a-judge)** và **Error Analysis (E1–E5)** cho đồ án cuối kỳ.
