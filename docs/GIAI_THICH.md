# RailGuard: giải thích toàn bộ đồ án

> Tài liệu này giải thích **đồ án đang có gì, vì sao làm như vậy, và cách đọc các con số**, theo đúng thứ tự của báo cáo [BAO_CAO.md](BAO_CAO.md). Số liệu chi tiết: [RESULTS.md](RESULTS.md); quy tắc v2: [PROTOCOL_V2.md](PROTOCOL_V2.md). Nhật ký quyết định: [DECISIONS.txt](DECISIONS.txt) (bản sao của `outputs/real_eval/DECISIONS.txt`).

---

## 1. Bài toán

### 1.1. Bối cảnh và động lực (BAO_CAO mục 1.1–1.2)

- **Vùng nguy hiểm** là dải giữa vạch an toàn và mép sân ga: tàu vào hoặc rời ga có thể va quệt, luồng gió kéo người, hành khách có thể rơi xuống đường ray; lúc lên xuống tàu khách hay chen qua vạch.
- **Giám sát hiện nay** dựa vào nhân viên, loa và camera cố định: khó bao quát sân ga dài khi đông, và phải lắp ở từng ga.
- **Camera gắn trên thân tàu** (như RailEye3D) nhìn dọc sân ga: chỉ cần lắp trên tàu là giám sát được mọi ga tàu dừng.
- **Động lực:** cảnh báo sớm cho lái tàu và nhân viên; một hệ thống dùng cho mọi ga; vạch sơn có màu và gần thẳng nên hợp với xử lý ảnh cổ điển, trong khi gần như không có dữ liệu nhãn vạch để huấn luyện.

### 1.2. Bài toán trong một câu

Từ **một ảnh** chụp bởi camera gắn trên thân tàu đang đỗ ở sân ga, cho biết **hành khách nào đang đứng vượt vạch an toàn**.

- **Đầu vào:** một ảnh RGB 1088×1920, cộng thông tin "đường ray nằm ở phía nào của ảnh" (biết từ cách lắp camera).
- **Đầu ra:** mỗi người được gán **SAFE** (an toàn), **DANGER** (vượt vạch) hoặc **UNKNOWN** (không đủ thông tin để phán). Mỗi frame: có cần cảnh báo hay không.
- **Nguyên tắc an toàn:** khi không chắc thì trả UNKNOWN, **không bao giờ mặc định SAFE**.

**Vì sao chỉ dùng một ảnh?** Camera đi theo tàu, nên mỗi lần dừng là một ga mới, một góc nhìn mới. Không có thời gian hiệu chỉnh trước, cũng không thể dựa vào các frame cũ. Vì vậy vạch phải được dò lại tự động trên từng ảnh.

**Thách thức:** người bị che khi chen ở cửa tàu; thân tàu phản chiếu tạo ra "người giả"; vạch khác nhau giữa các ga và bị người che; dữ liệu không có toạ độ vạch và chỉ có ảnh của hai ga.

### 1.3. Ba đường cần biết trên sân ga

```
  thân tàu │ (đường ray) │ E ─── mép sân ga
                          │   (dải đá viền)
                          │ L_track ┐
                          │         ├ dải sơn vạch an toàn
                          │ L_safe  ┘  ← L: vạch an toàn dùng để phán
                          │   (sân ga, nơi an toàn)
```

- **L (vạch an toàn):** mép **phía sân ga** của dải sơn (`L_safe`). Bàn chân vượt qua L về phía đường ray → DANGER.
- **E (mép sân ga):** ranh giới giữa sân ga và đường ray. Người có "chân" nằm bên kia E (lơ lửng trên đường ray) gần như chắc chắn là **bóng phản chiếu** trên thân tàu, không phải người thật.
- **Vùng nguy hiểm Z:** dải giữa L và E.

---

## 2. Dữ liệu (BAO_CAO mục 3)

| Bộ dữ liệu | Là gì | Dùng để làm gì |
|---|---|---|
| **RailEye3D, ga Stockerau** | 37 frame, 252 người (41 vi phạm). Người đứng xa mép, mép ít bị che → **ga dễ** | **Val:** chọn mọi tham số và cấu hình |
| **RailEye3D, ga Fels** | 273 frame, 1039 người (385 vi phạm). Khách chen sát cửa tàu, che mép → **ga khó** | **Test:** báo cáo kết quả |
| **Nhãn L/E tự gán** | RailEye3D không có toạ độ vạch, nhóm tự vẽ L_safe, L_track, E cho từng frame bằng công cụ `railguard label-lines`; chốt bằng mã băm SHA-256 | Đo sai số bộ dò vạch trực tiếp; tách lỗi theo module. **Không dùng để train**, và **pipeline chạy thật không bao giờ dùng** |
| **danger_zone** | 640 ảnh từ 14 ga tàu điện ngầm Moscow (Roboflow, CC BY 4.0), có nhãn vùng nguy hiểm; chia theo ga: 10 train / 2 val / 2 test | Chọn ngưỡng bộ dò vạch bằng dữ liệu (v2); train YOLO11n-seg đối chứng |

**Nhãn để chấm điểm** là thuộc tính `beyond_safety_line` (người có vượt vạch không) có sẵn trong RailEye3D.

**Vì sao không có rò rỉ dữ liệu:** mọi tập đều chia **theo ga**, nên không có frame nào của cùng một video vừa ở val vừa ở test.

**Vì sao RailEye3D chỉ có val và test:** không tham số nào được học trên RailEye3D. Tập "train" của đồ án là **COCO** (cho YOLO) và **danger_zone train** (cho ngưỡng bộ dò vạch và YOLO11n-seg). Stockerau dùng để chọn `conf`, imgsz, κ, phương pháp dò vạch, cỡ detector và các luật; Fels chỉ để chấm. Không thể tách thêm một ga RailEye3D làm train vì chỉ có hai ga có ảnh.

---

## 3. Phương pháp (BAO_CAO mục 4)

### 3.1. Pipeline

```
Ảnh ─► Nhánh người: YOLO11m tìm người (box)
  │              │
  │              ▼ (P) xoá các cạnh nằm trong box người
  └────► Nhánh vạch: mặt nạ màu → Canny → Hough/RANSAC → chọn cặp (L, E)
                 │
                 ├─ tìm được L và E ─► (R) bỏ box có chân bên kia E quá 0.5 × bề rộng box
                 └─ không tìm được ─► (F) chỉ dò L, coi biên ảnh là E
                                        └─► (H) ước lượng E ≈ L + 0.507 × chiều cao người, rồi áp R
                                                   │
                                                   ▼
                          Phán quyết: chân vượt L → DANGER; còn lại SAFE; không có vạch → UNKNOWN
```

**Hai nhánh dùng kết quả của nhau:**

| Chỗ dùng | Lấy gì từ nhánh kia |
|---|---|
| Luật **P** (nhánh vạch) | Box người, để xoá viền người trước bước Hough |
| Luật **R**, **H** (nhánh người) | E và L **tự dò**, để loại bóng phản chiếu |
| **Phán quyết** | L, E **tự dò**, để so với điểm chân |

Vì vậy lỗi có thể lan: E dò lệch vào trong sân ga → R loại nhầm người thật.

### 3.2. Các module

| Module | Làm gì | Kỹ thuật | Code |
|---|---|---|---|
| **M1: tiền xử lý toàn ảnh** | CLAHE, gamma, lọc nhiễu, chống chói | Có trong code nhưng **tắt** ở cấu hình cuối (dùng ảnh gốc); đã thử trên val, không cải thiện F1 (mục 5.2.6) | [preprocessing.py](../railguard/preprocessing.py) |
| **M2: dò vạch** | Tìm L và E trong ảnh | Xử lý ảnh cổ điển (mục 3.3) | [boundaries.py](../railguard/boundaries.py) |
| **M3: phát hiện người** | Tìm box từng người, lấy **điểm chân** = tâm cạnh đáy box | YOLO11m pretrained COCO, **không train lại**; `conf` 0.50, ảnh 1280 | [detection.py](../railguard/detection.py) |
| **M4: phán quyết** | So điểm chân với L, E | Hình học: dấu của khoảng cách điểm–đường thẳng | [geometry.py](../railguard/geometry.py), [pipeline.py](../railguard/pipeline.py) |

**Tiền xử lý thực tế nằm sẵn trong từng nhánh:** M2 chuyển ảnh sang HSV/LAB, dùng ngưỡng trắng **thích nghi theo từng ảnh** (từ phân vị 90 của độ sáng), làm sạch mặt nạ bằng hình thái học (mở 3×3, đóng 5×5), lọc Gauss 5×5 trước Canny. YOLO dùng letterbox và chuẩn hoá mặc định của Ultralytics.

### 3.3. Nhánh dò vạch: 8 phương pháp

- **7 phương pháp cổ điển**, cùng khung "mặt nạ màu → Canny → tìm đường thẳng → chọn cặp (L, E)", khác nhau ở:
  - không gian màu: **HSV** hoặc **LAB**;
  - cách gom đoạn thẳng thành đường: **Hough trực tiếp** (`canny_hough`), **phân cụm** (`hough_cluster`) hoặc **RANSAC** (`hough_ransac`);
  - cộng thêm `hybrid_region_evidence` dùng bằng chứng vùng (sàn sáng chuyển sang hố ray tối).
- **1 phương pháp học được:** YOLO11n-seg train trên danger_zone, tô vùng nguy hiểm rồi fit hai cạnh mask thành L, E.
- **Chọn cặp (L, E):** L phải có vệt sơn hẹp, đều và phía an toàn là nền sân ga; E là nơi sàn sáng chuyển sang hố ray tối; L và E phải hội tụ về cùng một điểm tụ. Không cặp nào đủ tin cậy thì bộ dò **bỏ cuộc**.

Chỉ YOLO11n-seg là **mô hình** theo nghĩa có trọng số được huấn luyện; 7 phương pháp kia là thuật toán xử lý ảnh cộng một bộ ngưỡng. Nên gọi chung là **"bộ dò vạch"**.

### 3.4. Bốn luật hình học tự thiết kế (R, F, P, H)

Mỗi luật sinh ra để sửa **một loại lỗi đã đo được** trong lúc phân tích:

| Luật | Lỗi gặp phải | Cách sửa | Hiệu quả (Fels, v2, như BAO_CAO mục 6.3) |
|---|---|---|---|
| **R** (Reflection: lọc phản chiếu) | Thân tàu bằng thép phản chiếu hành khách; YOLO phát hiện cả bóng → báo động sai | Bỏ box có chân nằm bên kia E quá 0.5 × bề rộng box | Báo động sai 67 → 8 (với vạch gán tay: 80 → 9, không mất người vi phạm nào) |
| **F** (Fallback: chỉ có L) | Ga đông, khách đứng sát cửa che mất E → bộ dò bỏ cuộc → cả frame UNKNOWN | Dò riêng L (đường có sơn phía đường ray, không có sơn phía sân ga), coi biên ảnh là E | Frame không có vạch 40 → 8; F1 +0.095 |
| **P** (Person mask: che người) | Viền người bị nhầm thành vạch | Xoá các điểm cạnh nằm trong box người trước Hough | Chỉ có lợi khi đi cùng F |
| **H** (Height: E theo chiều cao) | Khi dùng F thì không có E thật, nên R không chạy được → bóng phản chiếu lọt lại | Do phối cảnh, khoảng L→E tỉ lệ với chiều cao người ở cùng độ sâu: E ≈ L + κ × chiều cao box, κ = 0.507 (đo trên val) | Báo động sai 44 → 7, không mất người vi phạm nào |

Code: [single_image.py](../railguard/single_image.py), cấu hình cuối gom lại ở [final_pipeline.py](../railguard/final_pipeline.py) (cả đánh giá lẫn demo dùng chung file này).

---

## 4. Thiết lập thực nghiệm (BAO_CAO mục 5)

### 4.1. Hai giai đoạn: v1 và v2

Đây là điểm quan trọng nhất để hiểu các con số.

**Vấn đề ban đầu:** các ngưỡng của bộ dò vạch (Canny, Hough...) được **chỉnh tay** trên vài ảnh có sẵn, và các luật R/F/P/H được thiết kế từ phân tích lỗi có xem ảnh Fels. Kết quả trên Fels vì vậy có thể "lạc quan".

**v1, giai đoạn phát triển:**
- Ngưỡng bộ dò vạch: **chỉnh tay**.
- Phân tích lỗi trên cả Stockerau và Fels để thiết kế R, F, P, H. Mọi lựa chọn cuối cùng dựa trên Stockerau.
- Kết quả Fels: **F1 0.788**, nhưng là **"dev-test" (lạc quan)**.

**v2, protocol kiểm chứng (giống train/val/test chuẩn):**

| Bước | Làm gì | Dữ liệu |
|---|---|---|
| **G0** | Khai báo trước quy tắc chọn, ghi giờ vào DECISIONS.txt | — |
| **G1** | Dò lưới **63 tổ hợp** ngưỡng (7 phương pháp × 3 hệ số Canny × 3 mức Hough); giữ top 5 trên train, chọn theo trung bình val | Train: danger_zone 10 ga. Val: danger_zone 2 ga + Stockerau |
| **G1b** | Train **YOLO11n-seg** tô vùng nguy hiểm (bộ dò học được, để đối chứng), trên GPU | danger_zone |
| **G2** | Chọn bộ dò vạch trong 3 ứng viên theo **F1 phát hiện vi phạm**; ablation cỡ detector và R/F/P/H | Stockerau |
| **G3** | **Khoá code bằng mã băm**, chấm Fels **đúng một lần** | Fels |
| **G4** | Phân tích lỗi (không sửa phương pháp nữa) | Fels |
| **G5** | Đổi chiều: val Fels, test Stockerau, để kiểm tra độ ổn định | Hai ga đổi vai |

Kết quả Fels: **F1 0.752**. Đây là **kết quả test chính thức**.

Code: [m2_select.py](../railguard/m2_select.py) (G1), [seg_m2.py](../railguard/seg_m2.py) (G1b), [g2.py](../railguard/g2.py)–[g5.py](../railguard/g5.py).

### 4.2. Phễu chọn của hai bài toán con

| | Dò vạch | Phát hiện người |
|---|---|---|
| **Thử** | 8 phương pháp (7 cổ điển + 1 học được); 63 tổ hợp ngưỡng | 5 cỡ YOLO11 (n/s/m/l/x); lưới `conf` 0.10–0.80 × imgsz 640/1280; YOLO11n-pose làm detector; 4 cách lấy điểm chân |
| **Lọc** | 3 ứng viên, mỗi ứng viên đi một đường: **(a)** dò lưới 63 tổ hợp trên danger_zone → `lab_hough_ransac` ×1.4 chặt; **(b)** ngưỡng chỉnh tay, chọn 1/7 trên Stockerau → `hsv_canny_hough`; **(c)** YOLO11n-seg | Chọn lần lượt: `conf`/imgsz → cỡ detector → cách lấy điểm chân |
| **Chọn cuối (Stockerau)** | (a) 0.963 = (b) 0.963 > (c) 0.950 → chọn **(a)** theo quy tắc hoà | **YOLO11m**, `conf` 0.50, imgsz 1280, **tâm đáy box** |
| **Có train không** | Có: chọn ngưỡng trên danger_zone; fine-tune YOLO11n-seg (đối chứng) | Không: trọng số COCO |

Câu nên nói khi trình bày: *"Phần dò vạch thử 7 phương pháp cổ điển và 1 phương pháp học được, vòng cuối so 3 ứng viên và chọn (a). Phần phát hiện người dùng YOLO11 có sẵn, so 5 cỡ model và chọn YOLO11m."*

### 4.3. Cách tính điểm

- **F1 theo người (chỉ số chính):**
  - TP: người vi phạm bị phán DANGER.
  - FN: người vi phạm bị phán SAFE/UNKNOWN, **bị detector bỏ sót**, hoặc ở frame không có vạch. (Tính end-to-end: lỗi của mọi module đều bị phạt.)
  - FP: người an toàn hoặc box thừa (bóng phản chiếu) bị phán DANGER.
  - Không dùng accuracy vì dữ liệu mất cân bằng (16–37% người vi phạm).
- **F1 theo frame:** "frame này có cần cảnh báo không?" (frame UNKNOWN không tính).
- **`success@τ` của bộ dò vạch:** tỉ lệ frame mà cả L và E lệch không quá τ so với nhãn tự gán (v2: τ = 2.5% bề rộng ảnh).
- **Khoảng tin cậy 95% (CI):** bootstrap theo khối 10 frame liền nhau, 2000 lần. Nếu CI của một chênh lệch **không chứa 0** thì chênh lệch đó đáng tin.
- **Ghép box dự đoán với box nhãn:** IoU ≥ 0.5.

---

## 5. Kết quả và ý nghĩa (BAO_CAO mục 6)

### 5.1. Con số chính trên Fels

| Cấu hình | Precision | Recall | F1 |
|---|---|---|---|
| **Baseline:** YOLO11m + bộ dò chọn trên danger_zone, không có R/F/P/H | 0.743 | 0.504 | 0.601 |
| Đối chứng: YOLO11m + bộ dò học được (YOLO11n-seg) + R + F + P + H | 0.980 | 0.626 | 0.764 |
| v1: YOLO11m + bộ dò chỉnh tay + R + F + P + H | 0.963 | 0.667 | 0.788 *(lạc quan)* |
| **v2 (đề xuất): YOLO11m + bộ dò chọn trên danger_zone + R + F + P + H** | **0.971** | **0.613** | **0.752** *(chính thức)* |
| Trần: box người đúng + vạch gán tay | 1.000 | 0.875 | 0.934 |

- **v2 hơn baseline +0.151** (CI +0.094 đến +0.204). Baseline dùng cùng detector và cùng bộ dò vạch với v2, nên toàn bộ mức tăng đến từ R/F/P/H.
- *Các "gốc" khác trong tài liệu làm việc:* gốc YOLO11n cùng bộ dò vạch (F1 0.595): +0.157 (CI +0.100 đến +0.211), là phép so khai báo trước trong DECISIONS.txt; gốc YOLO11n + bộ dò chỉnh tay (F1 0.649): +0.103 (CI +0.045 đến +0.158). **Khi trình bày, chỉ dùng baseline 0.601 và +0.151** như báo cáo (xem câu hỏi ở mục 12).
- **Đối chứng nhỉnh hơn v2 0.012 nhưng không có ý nghĩa thống kê** (CI −0.023 đến +0.044); bộ dò học được chỉ tìm ra vùng ở 8/273 frame, phần còn lại đi qua luật F (mục 5.2.5).
- **Theo frame: precision 1.000**, nghĩa là không có frame nào bị báo động sai.
- **Precision cao, recall thấp hơn:** hệ thống ít khi báo nhầm, nhưng vẫn bỏ sót người (chủ yếu người bị che khuất).
- **Vì sao v2 thấp hơn v1 (−0.037)?** Hai cấu hình **giống hệt nhau**, chỉ khác ngưỡng bộ dò vạch, nên toàn bộ chênh lệch đến từ bộ dò vạch (mục 6). **Không được đổi lại ngưỡng v1 sau khi thấy kết quả test**, vì như vậy là chọn theo tập test.
- **Trần 0.934:** ngay cả khi box và vạch đều đúng, 48 người đứng sát vạch vẫn bị phán SAFE, do quy ước của nhãn.

### 5.2. Dò vạch

#### 5.2.1. Bảy phương pháp cổ điển, ngưỡng chỉnh tay (v1)

- `hsv_canny_hough` được chọn trên Stockerau: dò đúng 89% frame, không bỏ cuộc frame nào. Trên Fels: 58% frame đúng.
- Bộ dò vạch **hoặc rất chính xác (sai 1–2 px), hoặc hỏng hẳn** (lệch hàng trăm pixel hoặc bỏ cuộc). Hỏng nhiều khi đông người: frame từ 6 người trở lên bỏ cuộc 29%.

#### 5.2.2. Dò lưới 63 tổ hợp trên danger_zone (v2)

- Tổ hợp được chọn: `lab_hough_ransac` ×1.4 chặt, điểm val 0.5963, thắng sát nút (0.5961).
- Trên Moscow mọi tổ hợp đều yếu (≤ 35%), vì bộ dò dựa vào màu sơn mà nhiều ga ngầm dùng dải tối hoặc đổi màu đá.
- **Điểm đáng chú ý:** ngưỡng chỉnh tay **bị loại ngay ở bước train** (hạng 39/63 trên Moscow train). Nếu được xét ở val, điểm của nó là **0.618, cao hơn tổ hợp được chọn**, nhờ Stockerau 0.946. Chính bước lọc trên ga ngầm đã loại bộ ngưỡng hợp với ga ngoài trời: thêm một biểu hiện của domain shift.

#### 5.2.3. Bộ dò học được (YOLO11n-seg)

- Trên 2 ga test Moscow: `success@τ` **0.83**, tốt hơn hẳn bộ dò cổ điển.
- Trên Stockerau: **0/37 frame**. Model không nhận ra vạch ở ga ngoài trời.
- → **Học trong một miền không chuyển được sang miền khác.**

#### 5.2.4. Chọn 1 trong 3 ứng viên

Trên Stockerau, F1 phát hiện vi phạm: (a) 0.963, (b) 0.963, (c) 0.950. (a) và (b) hoà → chọn (a) theo quy tắc khai báo trước. **Stockerau không phân biệt được hai bộ ngưỡng.**

#### 5.2.5. Cổ điển hay học được? Tuỳ ga

- Bộ dò học được thắng ở cả **4 ga ngầm Moscow**; bộ dò cổ điển (ngưỡng chỉnh tay) thắng ở cả **2 ga ngoài trời**.
- F1 vi phạm trên Fels: (a) 0.752 · (b) 0.788 · (c) 0.764. Với (c), gần như mọi frame RailEye3D đi qua luật F, nên 0.764 thực chất là F1 của luật F.
- → Cách nào tốt hơn **tuỳ ga**: ga đó có giống dữ liệu dùng để train hoặc chọn tham số hay không. Muốn chọn đúng cần **val cùng loại ga**.

#### 5.2.6. Tiền xử lý: CLAHE và gamma có giúp không?

Áp CLAHE hoặc gamma lên ảnh đưa vào bộ dò vạch, YOLO vẫn nhận ảnh gốc, ngưỡng giữ nguyên. Chỉ chạy trên Stockerau, chỉ để báo cáo.

| Tiền xử lý | (a) v2: dò vạch đúng | (a) v2: F1 | (b) v1: dò vạch đúng | (b) v1: F1 |
|---|---|---|---|---|
| **Ảnh gốc (cấu hình cuối)** | 0.811 (30/37) | **0.963** | **0.946** (35/37) | **0.963** |
| CLAHE (clip 2.0, lưới 8×8, kênh L) | **0.892** (33/37) | 0.937 | 0.703 | 0.923 |
| Gamma 1.4 (làm sáng) | 0.703 | 0.963 | 0.838 | 0.950 |
| Gamma 0.7 (làm tối) | **0.892** | 0.963 | 0.622 | 0.950 |

- **Không biến thể nào cho F1 cao hơn ảnh gốc**, nên giữ ảnh gốc là có cơ sở.
- Với ngưỡng v1 (chỉnh tay trên ảnh gốc), mọi phép M1 đều làm dò vạch kém đi rõ (mất 4–12 frame).
- Với ngưỡng v2, CLAHE dò đúng thêm 3 frame nhưng F1 còn giảm: ở frame 90 và 120, E bị đặt lệch và R loại nhầm 2 người thật (đúng kiểu lỗi ở mục 6).
- Cỡ mẫu nhỏ (37 frame, mỗi người ≈ 0.013 F1), chưa đủ kết luận chắc chắn. Muốn thử M1 cho hợp lệ thì phải chọn lại ngưỡng trên ảnh đã tiền xử lý.

Code: [preprocess_eval.py](../railguard/preprocess_eval.py).

### 5.3. Phát hiện người

#### 5.3.1. `conf` và imgsz

Quét `conf` 0.10–0.80 × imgsz 640/1280 trên Stockerau → **`conf` 0.50, imgsz 1280** (F1 val 0.935 so với 0.923 ở mặc định). Dùng thẳng YOLO11n-pose làm detector chỉ bắt 18% người → **loại**.

#### 5.3.2. Cỡ detector: kết quả âm

| Detector | F1 val (vạch gán tay) | Recall detector (test) | Box thừa (test) | F1 test (đầy đủ, v1) |
|---|---|---|---|---|
| YOLO11n | 0.962 | 0.794 | 62 | 0.746 |
| YOLO11s | 0.950 | 0.818 | 110 | 0.776 |
| **YOLO11m** | **0.963** | 0.842 | 125 | **0.788** |
| YOLO11l | 0.938 | 0.837 | 132 | 0.781 |
| YOLO11x | 0.963 | 0.843 | 150 | 0.764 |

- Chọn trên Stockerau **với vạch gán tay** (để tách riêng chất lượng detector). YOLO11m hoà YOLO11x → lấy model nhỏ hơn.
- Từ m lên x: recall gần như không đổi, nhưng box thừa tăng 125 → 150 (chủ yếu là bóng phản chiếu).
- Người bị sót là **người bị che nặng**: che 75% → YOLO11m sót 41/48; che 100% → sót 7/7. YOLO11m và YOLO11x sót **65 người trùng nhau**.
- → **Tăng cỡ model không giải quyết được người bị che.** Đây là kết quả âm nhưng có giá trị.

#### 5.3.3. Điểm chân: tâm đáy box hay mắt cá chân?

| Điểm chân | F1 val | F1 test |
|---|---|---|
| **Tâm đáy box (cấu hình cuối)** | 0.963 | 0.752 |
| Box từ pose, tâm đáy (đối chứng) | 0.963 | 0.763 |
| Mắt cá, thiếu thì dùng box | 0.963 | 0.777 |
| Mắt cá, thiếu thì UNKNOWN | 0.962 | 0.752 |

- Stockerau **hoà** nên theo quy tắc khai báo trước **giữ tâm đáy box**.
- Trên Fels, mắt cá + fallback hơn **+0.025** (CI +0.007 đến +0.046), nhưng vì là kết quả test nên chỉ ghi nhận làm **hướng phát triển**.

Code: [footpoint_eval.py](../railguard/footpoint_eval.py).

### 5.4. Bảng 2×2: lỗi nằm ở module nào?

Bảng như BAO_CAO mục 6.4: bộ dò vạch chỉnh tay, chưa có R/F/P/H.

| | Vạch gán tay | Vạch tự dò |
|---|---|---|
| Box người đúng | 0.934 | 0.817 |
| YOLO11m | 0.735 | 0.653 |

- Thay box đúng bằng YOLO11m mất **0.16–0.20 F1**; thay vạch gán tay bằng vạch tự dò mất **0.08–0.12**.
- → **Detector là nút thắt lớn nhất**, gấp đôi bộ dò vạch. (Bảng cùng loại với YOLO11n ở giai đoạn đầu cho 0.743 / 0.649, cùng kết luận.)

### 5.5. Ablation các luật (Fels)

| Cấu hình | F1 v1 | F1 v2 |
|---|---|---|
| YOLO11n + bộ dò vạch | 0.649 | 0.595 |
| **YOLO11m + bộ dò vạch (baseline)** | 0.653 | 0.601 |
| + R | 0.705 | 0.621 |
| + R + F | 0.749 | 0.716 |
| + R + F + P | 0.755 | 0.710 |
| **+ R + F + P + H** | **0.788** | **0.752** |

Quy luật giống nhau ở cả hai bộ ngưỡng: **R tăng precision, F tăng recall, H dọn bóng phản chiếu mà F để lọt, P giúp khi đi cùng F.** So với baseline (YOLO11m, cùng bộ dò vạch): +0.135 (v1), +0.151 (v2).

### 5.6. Đổi chiều (G5: val Fels, test Stockerau)

- Khi lấy **Fels (khó) làm val**, quy trình **tự chọn ngưỡng chỉnh tay** (b): F1 val (a) 0.776, **(b) 0.788**, (c) 0.764. Khớp với kết luận ở 5.2.
- Chiều đổi chọn lại từ đầu: ứng viên (a) thành `hsv_canny_hough` ×1.4 chặt, và **detector được chọn là YOLO11n** (F1 val: n 0.743, s 0.733, m 0.735, l 0.723, x 0.714). Các cỡ chênh nhau dưới 0.03 F1, nên **lựa chọn cỡ detector không ổn định**, khớp với kết quả âm ở 5.3.2.
- F1 trên Stockerau (test): **0.949**, thấp hơn baseline cùng detector (YOLO11n + bộ dò vạch, 0.962) **−0.013** (CI −0.039 đến 0.000), tức đúng một người. Stockerau quá dễ để làm test.
- Theo protocol, mỗi chiều **chỉ chấm test cấu hình được chọn**; vì vậy bảng đổi chiều có các ô "–".
- → Bài học: **val phải cùng miền và đủ khó** mới phân biệt được các lựa chọn.

---

## 6. Phân tích lỗi trên Fels (BAO_CAO mục 7)

| Nguyên nhân bỏ sót (FN) | v1 | v2 |
|---|---|---|
| Detector bỏ sót (người bị che) | 66 | 63 |
| Phán SAFE (đứng sát vạch hoặc vạch lệch) | 39 | 42 |
| **R loại nhầm người thật (E dò sai)** | 10 | **25** |
| Frame không có vạch | 12 | 18 |
| Chân nằm ngoài ảnh | 1 | 1 |

- Lỗi lớn nhất ở cả hai phiên bản là **detector bỏ sót người bị che**, rồi đến người đứng sát vạch.
- v2 bắt ít hơn v1 21 người: 15 do R loại nhầm, 6 do frame không có vạch, tức **toàn bộ do bộ dò vạch**.
- **Vì sao ngưỡng Moscow kém trên Fels:** ngưỡng Canny cao hơn và Hough chặt hơn đòi hỏi đoạn cạnh dài và rõ. Ở Moscow ranh giới dài và ít bị che, nên ngưỡng cao lọc nhiễu tốt; ở Fels mép bị người che thành đoạn ngắn, nên ngưỡng cao làm mất bằng chứng: bộ dò bỏ cuộc, hoặc đặt E lệch khiến R loại nhầm người thật.
- Báo động sai (FP) rất ít: 10 (v1) và 7 (v2).

---

## 7. "Không train gì có ổn không?"

Ổn, và đây là lựa chọn có lý do:
- **YOLO11** dùng trọng số COCO có sẵn; lớp "person" của COCO đã đủ tốt, và không có dữ liệu cùng miền để fine-tune.
- **Bộ dò vạch** là xử lý ảnh cổ điển, đúng trọng tâm môn Xử lý ảnh.
- **Vẫn có bước "học" theo nghĩa chọn tham số bằng dữ liệu:** G1 dò lưới 63 tổ hợp trên danger_zone, theo đúng quy trình train/val/test.
- **Có thử train thật** (YOLO11n-seg trên danger_zone), và kết quả cho thấy model học được thất bại khi chuyển miền. Đây chính là bằng chứng cho lựa chọn cổ điển.

---

## 8. Demo (BAO_CAO mục 8)

```powershell
.\.venv\Scripts\python.exe -m railguard demo          # mở http://127.0.0.1:8502/
.\.venv\Scripts\python.exe -m railguard demo --check  # kiểm tra demo khớp kết quả test
```

- Tải ảnh lên hoặc chọn 1 trong 8 ảnh mẫu → chọn phía đường ray → bấm **Phân tích** (khoảng 1–2 s/ảnh trên CPU).
- Hiển thị: kết luận frame, ảnh kết quả v2 đặt cạnh cấu hình gốc hoặc v1, các bước trung gian (số box, dò được vạch hay dùng F, số bóng bị R/H loại), kết luận từng người.
- 8 ảnh mẫu: chạy đúng; R loại bóng; đông người dùng F + H; v2 tốt hơn v1; v2 kém hơn v1; v1 loại nhầm người quỳ; thất bại (UNKNOWN); ga Stockerau.
- `demo --check` chạy lại toàn bộ YOLO và khớp kết quả test **310/310 frame**, chứng minh demo chạy đúng code của báo cáo.

Code: [demo_app.py](../railguard/demo_app.py), giao diện [studio/demo.html](../railguard/studio/demo.html).

---

## 9. Hạn chế (nên tự nói ra khi trình bày)

1. Chỉ có **hai ga** RailEye3D có ảnh, nên kết luận chỉ đại diện cho hai cảnh.
2. **Fels không hoàn toàn mù:** đã được xem khi thiết kế R/F/P/H (v2 không chọn tham số nào trên Fels, nhưng thiết kế vẫn chịu ảnh hưởng).
3. **Stockerau nhỏ và dễ**, nên nhiều lựa chọn được quyết định bằng quy tắc hoà: (a) với (b), YOLO11m với YOLO11x, các cách lấy điểm chân. Khi đổi chiều, cỡ detector đổi thành YOLO11n.
4. danger_zone **khác miền** và nhãn vạch là suy ra từ polygon.
5. v2 chỉ chọn lại **tham số số**, cấu trúc các luật của bộ dò vạch vẫn do người thiết kế.
6. Nhãn vạch do **một người** gán.
7. **Trần 0.934** do quy ước nhãn với người đứng sát vạch.
8. **Tiền xử lý toàn ảnh** (CLAHE, gamma) mới thử sơ bộ trên Stockerau với ngưỡng giữ nguyên; nén chói và exposure fusion chưa thử.
9. Prototype học thuật, đo trên CPU, không dùng cho hệ thống an toàn thực tế.

---

## 10. Hướng phát triển

1. **Xin ảnh 4 ga RailEye3D chưa dùng** (đã có annotation, 1558 frame, 7043 người): vừa có val khó cùng miền, vừa có test mù thật.
2. **Người bị che khuất:** fine-tune detector, hoặc phát hiện đầu/vai rồi suy ra chân.
3. **Làm R bền hơn khi E sai:** chỉ áp R khi E có đủ bằng chứng.
4. **Bộ dò vạch học được cùng miền:** YOLO-seg train trên ảnh RailEye3D có nhãn vùng.
5. **Điểm chân bằng mắt cá** (+0.025 trên Fels), cần val khó hơn để chọn hợp lệ.
6. **Đưa CLAHE vào lưới chọn ngưỡng G1:** trên Stockerau, CLAHE giúp bộ dò v2 dò đúng 0.811 → 0.892, nhưng cần chọn lại ngưỡng cùng lúc thì mới đánh giá công bằng.

---

## 11. Bản đồ code và thư mục

| Đường dẫn | Nội dung |
|---|---|
| [railguard/boundaries.py](../railguard/boundaries.py) | M2: 7 phương pháp dò vạch, tham số Canny/Hough (`set_m2_params`) |
| [railguard/detection.py](../railguard/detection.py) | M3: YOLO bbox và pose |
| [railguard/geometry.py](../railguard/geometry.py), [pipeline.py](../railguard/pipeline.py) | M4: hình học và phán quyết |
| [railguard/single_image.py](../railguard/single_image.py) | F, R, H |
| [railguard/final_pipeline.py](../railguard/final_pipeline.py) | Cấu hình cuối (v2, v1, gốc), dùng chung cho đánh giá và demo |
| [railguard/line_labeler.py](../railguard/line_labeler.py), [line_labels.py](../railguard/line_labels.py), [line_eval.py](../railguard/line_eval.py) | Công cụ gán nhãn L/E và chấm bộ dò vạch |
| [railguard/factor_eval.py](../railguard/factor_eval.py), [ablation.py](../railguard/ablation.py) | Bảng 2×2, ablation D/R/F/P/H, bootstrap |
| [railguard/danger_zone.py](../railguard/danger_zone.py), [m2_select.py](../railguard/m2_select.py), [seg_m2.py](../railguard/seg_m2.py) | v2: dữ liệu Moscow, G1, YOLO-seg |
| [railguard/g2.py](../railguard/g2.py) … [g5.py](../railguard/g5.py) | v2: G2–G5 |
| [railguard/footpoint_eval.py](../railguard/footpoint_eval.py) | So sánh điểm chân |
| [railguard/station_compare.py](../railguard/station_compare.py) | Cổ điển hay học được, theo từng ga |
| [railguard/preprocessing.py](../railguard/preprocessing.py), [preprocess_eval.py](../railguard/preprocess_eval.py) | M1: CLAHE, gamma, lọc nhiễu; thử M1 trên Stockerau |
| [railguard/evaluate.py](../railguard/evaluate.py), [metrics.py](../railguard/metrics.py) | Chấm điểm theo người/frame |
| [railguard/demo_app.py](../railguard/demo_app.py) | Web demo |
| [railguard/cli.py](../railguard/cli.py) | Mọi lệnh `python -m railguard ...` |
| `tests/` | Unit test (`python -m pytest -q`) |
| `labels/lines/` | Nhãn L/E tự gán |
| `outputs/real_eval/` | Kết quả mọi lượt chạy và `DECISIONS.txt` (không commit; bản sao nhật ký ở `docs/DECISIONS.txt`) |
| `data/` | Ảnh RailEye3D và danger_zone (không commit; ảnh RailEye3D không được chia sẻ lại) |

---

## 12. Câu hỏi thường gặp khi bảo vệ

**Kết quả chính là bao nhiêu?** F1 0.752 trên Fels theo v2 (chấm một lần, code đã khoá), hơn baseline (YOLO11m + cùng bộ dò vạch, không có R/F/P/H; F1 0.601) **+0.151** (CI +0.094 đến +0.204), không có frame báo động sai.

**Sao DECISIONS.txt và RESULTS.md ghi +0.157, còn báo cáo ghi +0.151?** Cùng một hệ thống, khác baseline. Phép so khai báo trước dùng gốc YOLO11n (+0.157). Báo cáo dùng baseline **cùng detector YOLO11m**, để chênh lệch chỉ đến từ R/F/P/H; baseline này mạnh hơn một chút nên mức tăng nhỏ hơn (+0.151). Cả hai khoảng tin cậy đều không chứa 0.

**Sao báo cáo có cả 0.788?** Đó là v1, Fels đã được xem khi thiết kế nên lạc quan. Giữ lại để so sánh và để thấy chênh lệch chỉ đến từ ngưỡng bộ dò vạch.

**Có rò rỉ dữ liệu không?** Không theo nghĩa chọn tham số: chia theo ga, và v2 không chọn gì trên Fels. Có hạn chế đã nêu: Fels từng được xem khi thiết kế các luật.

**Đồ án có mấy phương pháp dò vạch?** 8: 7 phương pháp cổ điển và 1 học được (YOLO11n-seg). Vòng cuối so 3 ứng viên (a), (b), (c) và chọn (a).

**Phần phát hiện người có dùng vạch tự dò không?** Có. Pipeline chạy thật luôn dùng L, E tự dò cho luật R, H và phán quyết; box người lại được dùng cho luật P của bộ dò vạch. Vạch gán tay chỉ dùng trong thí nghiệm để đo riêng từng module (ví dụ khi chọn cỡ detector).

**Sao không dùng model lớn hơn?** Đã thử YOLO11l/x: không bắt thêm người, chỉ bắt thêm bóng phản chiếu. Khi đổi chiều, quy trình còn chọn YOLO11n; các cỡ chênh nhau dưới 0.03 F1.

**Ngưỡng chỉnh tay tốt hơn trên Fels, sao không dùng?** Vì chỉ biết điều đó sau khi chấm test; đổi lại là chọn theo tập test. Bản thân quy trình v2 đã loại ngưỡng chỉnh tay ngay ở bước train trên Moscow (hạng 39/63), dù nếu được xét ở val nó sẽ thắng: đây là bằng chứng của domain shift, và là lý do cần val cùng miền.

**Sao không dùng deep learning để dò vạch?** Đã thử YOLO11n-seg: tốt trong cùng miền (0.83) nhưng 0/37 frame ở ga ngoài trời.

**Lỗi lớn nhất còn lại là gì?** Detector bỏ sót người bị che (khoảng 63 người), rồi đến người đứng sát vạch (khoảng 42), rồi R loại nhầm khi E dò sai (25).

**Có tiền xử lý ảnh không? Sao không dùng CLAHE?** Có, nhưng nằm trong từng nhánh: chuyển HSV/LAB, ngưỡng trắng thích nghi theo ảnh, hình thái học, Gauss trước Canny. CLAHE/gamma toàn ảnh đã thử trên val (Stockerau): không biến thể nào hơn ảnh gốc về F1 (0.963), và với ngưỡng v1 còn làm dò vạch kém đi rõ, vì ngưỡng được chọn trên ảnh gốc (mục 5.2.6).

**Không có tập train thì sao gọi là train/val/test?** Không học tham số nào trên RailEye3D: YOLO học trên COCO, ngưỡng bộ dò vạch chọn trên danger_zone train. RailEye3D chỉ làm val (Stockerau) và test (Fels) (mục 2).

**Mắt cá có tốt hơn không?** Trên test thì có (+0.025), nhưng val hoà nên theo quy tắc vẫn giữ tâm đáy box; đây là hướng phát triển.
