# RailGuard: Protocol thực nghiệm v2 (chọn M2 trên danger_zone, test trên Fels)

> Tài liệu này mô tả protocol đang dùng từ ngày 30/11/2026. Kết quả của protocol cũ (chọn mọi thứ trên Stockerau, test trên Fels) nằm trong [RESULTS.md](RESULTS.md) và được giữ làm giai đoạn phát triển.
> Mọi quyết định có ghi thời gian, theo đúng thứ tự thực hiện, trong `outputs/real_eval/DECISIONS.txt` (bản sao: [DECISIONS.txt](DECISIONS.txt)).

## 1. Vì sao cần protocol mới

Các ngưỡng số của bộ dò vạch M2 (Canny, Hough…) được đặt bằng tay khi phát triển, dựa trên một số ít ảnh: Stockerau, vài ảnh Moscow và bộ "Golden 4-image" (theo nhật ký phát triển, nay đã gỡ khỏi repo; xem lịch sử git trước branch `protocol-v2`). Vì vậy chúng không được chọn theo một quy trình train/val có thể kiểm chứng.

Protocol v2 chọn lại các ngưỡng này trên một bộ dữ liệu khác (danger_zone, 14 ga Moscow), rồi chấm trên một ga RailEye3D chưa dùng để chọn bất kỳ tham số nào (Fels).

## 2. Bài toán

| | |
|---|---|
| Input | Một ảnh RGB từ camera gắn trên tàu, kèm phía đường ray (thông số lắp camera) |
| Output | SAFE / DANGER / UNKNOWN cho từng người; frame có hoặc không phải cảnh báo |
| Evaluation | So với nhãn `beyond_safety_line` của RailEye3D |

## 3. Dữ liệu và vai trò

| Tập | Dữ liệu | Nhãn dùng | Vai trò |
|---|---|---|---|
| **Train vạch** | danger_zone, 10 ga, 336 ảnh `reliable` | L/E suy ra từ polygon | Dò lưới tham số M2 |
| **Val vạch** | danger_zone, 2 ga (Kievskaya, Sretensky boulevard), 55 ảnh `reliable` + **Stockerau**, 37 frame | L/E suy ra (Moscow), L/E tự gán (Stockerau) | Chọn 1 cấu hình M2 |
| **Val end-to-end** | **Stockerau** (252 người, 41 vi phạm) | Box người + `beyond_safety_line` | Chọn detector, `conf`, R/F/P/H, κ |
| **Test** | **Fels** (273 frame, 1039 người, 385 vi phạm) | Box người + `beyond_safety_line`, L/E tự gán | Chấm **một lần** |
| *Test phụ M2* | danger_zone, 2 ga (Avtozavodskaya, Teatralnaya), 58 ảnh `reliable` | L/E suy ra | Chỉ báo cáo nếu xác nhận chưa được dùng khi phát triển M2 |

Mọi tập chia theo ga. Hai video của cùng một ga luôn nằm cùng một tập.

### 3.1. danger_zone

- **Nguồn:** Roboflow "Metro Detection" (xuất ngày 14/11/2026), 640 ảnh 720×1280 cắt từ 17 video điện thoại ở 14 ga tàu điện ngầm Moscow.
- **Nhãn gốc:** chỉ có polygon "danger-zone", đã khoét phần người đứng.
- **L/E** suy ra bằng RANSAC từ hai cạnh dài của polygon (`nhan/danger_zone_L_E_coordinates.csv`). Có 449/640 ảnh `reliable`.
- **Thống kê ảnh `reliable`:**

| Phần | Ga | Video | Ảnh | `reliable` | vàng | trắng/sáng | tối | đổi màu đá | Tàu bên trái / phải |
|---|---|---|---|---|---|---|---|---|---|
| train | 10 | 12 | 445 | 336 | 143 | 72 | 121 | 0 | 192 / 144 |
| val | 2 | 2 | 80 | 55 | 27 | 0 | 0 | 28 | 55 / 0 |
| test | 2 | 3 | 115 | 58 | 25 | 22 | 11 | 0 | 58 / 0 |

- **Quy ước L khác RailEye3D (kiểm tra bằng ảnh phóng to, G0).** Polygon dừng ở **mép phía đường ray** của dải sơn hoặc dải màu. L của danger_zone vì vậy ứng với `L_track` trong nhãn tự gán của nhóm, không phải `L_safe`. Điều này nhất quán ở cả bốn loại ranh giới. E của hai bộ khớp nhau (mép sân ga).
- **Hệ quả:** trên danger_zone, M2 chạy với quy ước `track_side_edge` và được so với L của danger_zone. Trong pipeline trên RailEye3D, M2 chạy với `safe_side_edge` và được so với `L_safe`. Tham số được chọn là chung; quy ước chỉ quyết định M2 báo cáo mép nào của dải sơn mà nó đã tìm được.

## 4. Pipeline suy luận

```
Ảnh ─► [M3] YOLO11: box người
  │            │
  │            ▼ (P) che box người
  └────► [M2] Dò L/E: mặt nạ màu HSV/LAB → Canny → Hough → chọn cặp (L, E)
               │
               ├─ tìm được L, E ──► (R) loại box có chân vượt E > 0.5·w
               └─ bỏ cuộc ──► (F) chỉ dò L, E = biên ảnh ──► (H) loại box có chân vượt L > κ·h + 0.5·w
                                               │
                                               ▼
                           [M4] Chân vượt L → DANGER; không có vùng → UNKNOWN
```

Code: [final_pipeline.py](../railguard/final_pipeline.py) (dùng chung cho ablation và demo).

## 5. Tham số nào được chọn ở đâu

| Thành phần | Tham số | Chọn trên | Cách chọn |
|---|---|---|---|
| M2 | Phương pháp (7 loại) | Train vạch → Val vạch | Dò lưới (mục 6) |
| M2 | `canny_scale`: hệ số nhân mọi ngưỡng Canny (mặc định 1.0, tức 65/145 cho ảnh xám và 35/110 cho mặt nạ màu) | Train vạch → Val vạch | {0.7, 1.0, 1.4} |
| M2 | Mức Hough: (`hough_votes_div`, `hough_minlen_frac`), mặc định (16, 0.10) | Train vạch → Val vạch | lỏng (24, 0.07), mặc định (16, 0.10), chặt (12, 0.13) |
| M3 | Cỡ YOLO, `conf`, imgsz | Stockerau | F1 val với vạch gán tay; hoà thì lấy model nhỏ hơn |
| R | Biên 0.5 × bề rộng box | Cố định từ trước | — |
| F, P, H | Giữ hay bỏ | Stockerau | Giữ nếu F1 val không giảm |
| H | κ | Stockerau | Trung vị (L→E)/chiều cao người trên nhãn tay |
| **Fels** | **Không tham số nào** | — | Chỉ chấm |

Các ngưỡng của M2 được đưa thành tham số qua `boundaries.set_m2_params(...)`. **Với giá trị mặc định, kết quả M2 khớp từng toạ độ với lượt chạy trước ở 310/310 frame, cả khi có lẫn không có P** (kiểm tra trong G0).

## 6. Quy tắc chọn M2 (khai báo trước khi chạy)

- **Độ đo chính:** `success@τ`, tức tỉ lệ ảnh mà **cả L và E** có độ lệch vuông góc lớn nhất (trên 50 điểm dọc vạch nhãn) không quá τ. Ảnh M2 bỏ cuộc tính là thất bại. Hàm đo là `line_eval.evaluate_frame`, dùng chung với RailEye3D.
- **τ = 2.5% bề rộng ảnh:** 18 px cho danger_zone (720 px), 27.2 px cho RailEye3D (1088 px).
- **Lưới:** 7 phương pháp × 3 `canny_scale` × 3 mức Hough = **63 tổ hợp**. Tổ hợp mặc định có trong lưới.
- **Bước train:** chạy cả 63 tổ hợp trên 336 ảnh train; giữ **top 5** theo `success@τ`, hoà thì xét IoU vùng trung bình.
- **Bước val:** với top 5, điểm val = trung bình (`success@τ` trên Moscow val, `success@τ` trên Stockerau). Chọn điểm cao nhất. Hoà thì lấy tổ hợp có điểm train cao hơn; vẫn hoà thì lấy tổ hợp gần mặc định hơn (ít tham số khác mặc định hơn).
- **Báo cáo thêm (không dùng để chọn):** thứ hạng của tổ hợp mặc định; kết quả theo `boundary_type`; điểm val khi bỏ Kievskaya (xem mục 8.2).
- **Lựa chọn được giữ nguyên dù kết quả sau đó thế nào.**

### 6.1. M2 học được (YOLO11n-seg), khai báo trước khi train

- **Dữ liệu:** polygon danger_zone (giấy phép CC BY 4.0, Roboflow "Metro Detection"), xuất sang YOLO-seg: train 445, val 80, test 115 ảnh, chia theo ga. **Không dùng ảnh RailEye3D nào để train.**
- **Train (cố định, không chỉnh):**
  - fine-tune `yolo11n-seg.pt` (COCO): 100 epoch, imgsz 640, batch 16, patience 30, seed 0, deterministic;
  - optimizer `auto` và augmentation mặc định của Ultralytics;
  - `best.pt` chọn theo fitness trên danger_zone val.
- **Từ mask ra L/E:**
  - hợp các mask; trên mỗi hàng ảnh phía dưới 35% chiều cao, lấy biên trái và biên phải của mask;
  - fit RANSAC `x = a·y + b`; E là cạnh phía đường ray, L là cạnh phía sân ga (`L_track`);
  - kiểm tra bằng polygon nhãn (mask đúng hoàn toàn): `success@τ` = 0.994 / 1.0 / 1.0 (train / val / test).
- **`conf`:** chọn trên danger_zone val trong {0.10, 0.25, 0.50} theo `success@τ`; hoà thì xét IoU, rồi lấy 0.25.
- **Trên RailEye3D:** L được dời sang mép phía sân ga của dải sơn bằng đoạn code đổi quy ước của M2 (`shift_to_safe`). Báo cáo cả bản trước và sau khi dời.
- **Chọn M2 cho pipeline (G2), quy tắc sửa ngày 30/11/2026, trước khi G1 tới bước val:**
  - **Ứng viên:** (a) M2 cổ điển chọn ở G1; (b) M2 cổ điển với tham số mặc định; (c) M2 học được (L đã dời sang `L_safe`; frame không có vùng thì chuyển sang F).
  - **Tiêu chí:** F1 phát hiện vi phạm theo người, **end-to-end trên Stockerau**, với YOLO11m + R + F + P + H. Mục tiêu chính của bài là phát hiện vi phạm, và chỉ dùng ga val.
  - **Chọn:** F1 cao nhất; hoà thì ưu tiên (a), rồi (b). Fels không được dùng.

## 7. Các giai đoạn

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| **G0** | Giải nén và viết loader danger_zone; kiểm tra quy ước L; thêm `track_side_edge`; đưa ngưỡng M2 thành tham số; kiểm tra tái lập; khai báo quy tắc | ✅ Xong (30/11/2026) |
| **G1** | Dò lưới M2 trên train vạch → chọn trên val vạch | ✅ Chọn `lab_hough_ransac`, Canny ×1.4, Hough chặt (mục 7.2) |
| **G1b** | M2 học được: train YOLO11n-seg trên danger_zone (GPU), chọn `conf` trên Moscow val; báo cáo Moscow test và Stockerau (mục 6.1) | ✅ Xong: Moscow test 0.83 nhưng Stockerau 0/37 (domain shift, mục 7.1) |
| **G2** | Chọn M2 cho pipeline trong (a)/(b)/(c) theo F1 end-to-end trên Stockerau (mục 6.1); ablation D/R/F/P/H trên Stockerau; chọn theo quy tắc cũ | ✅ Cấu hình cuối đã khoá (mục 7.3) |
| **G3** | Chấm Fels **một lần**: F1 theo người và theo frame, khoảng tin cậy, bảng 2×2, hình học M2 | ✅ F1 0.752 (mục 7.4) |
| **G4** | Phân tích lỗi; không thay đổi phương pháp nữa | ✅ Xong (mục 7.5) |
| **G5** | Đổi chiều (val Fels, test Stockerau); cập nhật demo; test phụ M2 trên Moscow (chờ xác minh) | ✅ Đổi chiều và demo xong (mục 7.6) |

### 7.1. Kết quả G1b: M2 học được

| | Moscow val | Moscow test | Stockerau |
|---|---|---|---|
| `success@τ` (τ = 2.5% bề rộng ảnh) | 0.673 | **0.828** | **0.000** (bỏ cuộc 37/37) |
| IoU vùng | 0.931 | 0.908 | 0 |

- **Train:** dừng sớm ở epoch 72; `best.pt` ở epoch 42. Mask mAP50 0.823 và mAP50-95 0.686 trên Moscow val. Mất 17 phút trên RTX 4050.
- **`conf`:** ba mức cho kết quả như nhau trên Moscow val, nên chọn 0.25 theo quy tắc hoà.
- **Domain shift:** trên Stockerau, model chỉ tìm thấy mask với độ tin cậy thấp (0.10–0.31), và mask nằm ở **khe tối giữa mép sân ga và thân tàu**, không phải ở dải sàn giữa E và vạch. Ở Moscow, vùng nguy hiểm là dải sàn sát tàu; ở ga ngoài trời với tàu áp sát mép, model gán nhầm sang khe tối gần nhất.
- **Không chỉnh lại trên Stockerau,** vì `conf` theo quy tắc được chọn trên Moscow val. Theo quy tắc của G2, M2 học được không thể thắng M2 cổ điển.


### 7.2. Kết quả G1: M2 cổ điển chọn trên danger_zone

| Hạng train | Tổ hợp (phương pháp, Canny, Hough) | Train (336) | Moscow val (55) | Stockerau (37) | Điểm val |
|---|---|---|---|---|---|
| 3 | **`lab_hough_ransac`, ×1.4, chặt** | 0.345 | 0.382 | 0.811 | **0.5963** |
| 1 | `hsv_hough_ransac`, ×1.4, mặc định | 0.351 | 0.327 | 0.865 | 0.5961 |
| 2 | `lab_hough_cluster`, ×1.4, chặt | 0.348 | 0.291 | 0.865 | 0.5779 |
| 5 | `hsv_canny_hough`, ×1.4, lỏng | 0.342 | 0.236 | 0.838 | 0.5371 |
| 4 | `hsv_canny_hough`, ×1.4, chặt | 0.342 | 0.273 | 0.784 | 0.5283 |
| 39 | *Mặc định cũ: `hsv_canny_hough`, ×1.0, mặc định* | — | — | — | không vào top 5 |

- **Trên Moscow, mọi tổ hợp đều yếu:** tốt nhất chỉ đạt 35%. Với ranh giới dải tối, gần như không tổ hợp nào làm được (khoảng 2%), vì M2 tìm vạch theo màu sơn. Với vạch trắng thì khoảng 72–75%, vạch vàng khoảng 41–45%.
- **Cả 5 tổ hợp đứng đầu đều dùng Canny ×1.4,** tức ngưỡng cạnh cao hơn mặc định.
- **Tổ hợp được chọn thắng sát nút** (chênh khoảng một ảnh), theo đúng quy tắc.
- **Ghi chú công khai (không dùng để chọn):** trong RESULTS cũ, `lab_hough_ransac` *với tham số mặc định* hay bỏ cuộc trên Fels. Đó là thông tin từ tập test nên không được dùng.

### 7.3. Kết quả G2: chọn M2 cho pipeline và ablation trên Stockerau

| Ứng viên M2 | F1 Stockerau (YOLO11m + R + F + P + H) | TP / FP / FN |
|---|---|---|
| **(a) G1: `lab_hough_ransac` ×1.4 chặt** | **0.963** | 39 / 1 / 2 |
| (b) mặc định cũ | 0.963 | 39 / 1 / 2 |
| (c) M2 học được (0/37 frame có vùng → toàn bộ qua F) | 0.950 | 38 / 1 / 3 |

- (a) và (b) hoà, nên theo quy tắc chọn (a).
- **Ablation với M2 mới:** D chọn YOLO11m; R giữ (hoà); F tăng 0.950 → 0.963; P và H giữ (hoà).
- **Cấu hình cuối đã khoá:** YOLO11m (`conf` 0.50, imgsz 1280) + M2 `lab_hough_ransac` (Canny ×1.4, Hough 12 / 0.13) + R + F + P + H (κ 0.507, biên 0.5).
- **Trên val:** hơn cấu hình gốc +0.014 F1 (95% CI +0.000 đến +0.039).
- Stockerau gần như không phân biệt được các ứng viên (đã biết từ trước), nên kết quả ở G3 là thông tin mới thật sự.

### 7.4. Kết quả G3: test trên Fels (chạy một lần)

Trước khi chạy, toàn bộ code được khoá bằng mã băm (`DECISIONS.txt`). Lựa chọn trên val được tính lại trong cùng lượt chạy và trùng với G2.

| Cấu hình trên Fels | Precision | Recall | **F1** | TP / FP / FN |
|---|---|---|---|---|
| Gốc: YOLO11n + M2 mặc định (protocol cũ) | 0.842 | 0.527 | 0.649 | 203 / 38 / 182 |
| Gốc: YOLO11n + M2 chọn trên Moscow | 0.796 | 0.475 | 0.595 | 183 / 47 / 202 |
| Cuối, protocol cũ: YOLO11m + M2 mặc định + R + F + P + H | 0.963 | 0.667 | 0.788 | 257 / 10 / 128 |
| **Cuối, protocol v2: YOLO11m + M2 chọn trên Moscow + R + F + P + H** | **0.971** | **0.613** | **0.752** | 236 / 7 / 149 |
| *Trần: box GT + vạch gán tay* | *1.000* | *0.875* | *0.934* | 337 / 0 / 48 |

**So sánh có cặp** (bootstrap theo khối 10 frame, khoảng tin cậy 95%):

| Cấu hình cuối v2 so với | Chênh F1 | Khoảng tin cậy 95% |
|---|---|---|
| Gốc cùng M2 (YOLO11n) | +0.157 | +0.100 đến +0.211 |
| Gốc cùng M2 và cùng detector (YOLO11m; baseline của BAO_CAO, F1 0.601) | +0.151 | +0.094 đến +0.204 |
| Gốc cũ (M2 mặc định) | +0.103 | +0.045 đến +0.158 |
| Cuối cũ (M2 mặc định) | **−0.037** | −0.073 đến −0.004 |

- **Theo frame:** precision 1.000, recall 0.895, F1 0.945. 16/273 frame UNKNOWN (protocol cũ: 9).
- **Hình học M2 trên Fels** (`success@2.5%`, bỏ cuộc, IoU):

| M2 | `success@27.2 px` | Bỏ cuộc | IoU |
|---|---|---|---|
| Chọn trên Moscow (`lab_hough_ransac` ×1.4 chặt) | 0.487 | 14.7% | 0.773 |
| Mặc định chỉnh tay (`hsv_canny_hough`) | 0.601 | 8.4% | 0.871 |

**Kết luận của G3:**
1. Các thành phần một ảnh vẫn hiệu quả: R + F + P + H cùng YOLO11m tăng F1 **+0.157** so với cấu hình gốc dùng cùng M2. Kết quả này lặp lại phát hiện của protocol cũ trên một M2 khác.
2. **Chọn tham số M2 trên ga ngầm Moscow làm M2 kém hơn trên ga ngoài trời:** tỉ lệ dò vạch đúng giảm từ 0.601 xuống 0.487, tỉ lệ bỏ cuộc gần gấp đôi. F1 cuối thấp hơn tham số chỉnh tay 0.037, và khoảng tin cậy không chứa 0. Đây là một ví dụ nữa về domain shift, cùng chiều với M2 học được ở G1b.
3. Stockerau không phân biệt được hai bộ tham số (cùng TP/FP/FN), nên quy tắc hoà, vốn ưu tiên bộ chọn trên nhiều dữ liệu hơn, đã chọn bộ kém hơn trên Fels. **Bài học:** dữ liệu dùng để chọn phải cùng miền với nơi triển khai; nhiều dữ liệu khác miền không thay được một val cùng miền đủ khó.

### 7.5. Kết quả G4: phân tích lỗi trên Fels

**Lỗi của cấu hình cuối v2, so với cấu hình cuối v1 (cùng thành phần, M2 chỉnh tay):**

| FN | v2 | v1 | FP | v2 | v1 |
|---|---|---|---|---|---|
| Detector bỏ sót (người bị che khuất) | 63 | 66 | Box thừa, frame có vùng M2 | 3 | 4 |
| Phán SAFE (đứng sát vạch hoặc vạch lệch) | 42 | 39 | Box thừa, frame dùng fallback | 3 | 3 |
| **R loại nhầm người thật (E dò sai)** | **25** | 10 | Người an toàn bị phán DANGER | 1 | 3 |
| Frame không có vùng | 18 | 12 | | | |
| Chân ngoài ảnh | 1 | 1 | | | |
| **Tổng** | **149** | **128** | **Tổng** | **7** | **10** |

- **Toàn bộ phần F1 bị mất so với v1 đến từ M2:** TP giảm 21 (257 → 236). Trong đó **R loại nhầm tăng 15** (vì E dò sai thường hơn) và **frame không có vùng tăng 6**. Detector và phần phán quyết gần như không đổi.
- **Theo từng frame** (dò vạch đúng ≤ 27.2 px):

| | M2 mặc định đúng | M2 mặc định sai |
|---|---|---|
| **M2 chọn trên Moscow đúng** | 111 | 22 |
| **M2 chọn trên Moscow sai** | **53** | 87 |

  53 frame chỉ M2 mặc định làm đúng; 22 frame chỉ M2 v2 làm đúng. 53 frame "v2 tệ hơn" chứa 65 người vi phạm, trong đó 26 bị bỏ sót.
- **M2 v2 kém hơn ở mọi mức đông người,** và khoảng cách lớn nhất ở frame đông:

| Số người | Frame | Đúng (v2 / mặc định) | Bỏ cuộc (v2 / mặc định) |
|---|---|---|---|
| 0–2 | 58 | 0.67 / 0.74 | 6.9% / 3.4% |
| 3–5 | 191 | 0.46 / 0.59 | 14.1% / 7.3% |
| 6+ | 24 | 0.25 / 0.33 | 37.5% / 29.2% |

- **Giải thích:** ngưỡng Canny cao hơn (×1.4) và Hough chặt hơn cần đoạn cạnh dài và rõ. Ở Moscow, ảnh có độ tương phản cao và ranh giới dài, không bị che, nên ngưỡng cao lọc nhiễu tốt. Ở Fels, mép sân ga bị người che thành từng đoạn ngắn, nên ngưỡng cao làm mất bằng chứng: M2 bỏ cuộc hoặc đặt E sai, và R loại nhầm người thật.
- **Ảnh minh hoạ** (`outputs/real_eval/g4/renders/`):
  - đúng: 1785, 3345;
  - lỗi một phần: 1590, 1605;
  - sai hẳn: 3510, 3825;
  - M2 v2 tệ hơn M2 mặc định: 1635, 3660.

  Trong ảnh: vạch trắng mảnh là `L_safe`/E gán tay; vòng tròn tím là góc box của người vi phạm theo nhãn.

### 7.6. Kết quả G5: đổi chiều (val Fels, test Stockerau)

Cùng các quy tắc G1 (bước val), G2 và G3; bước train của G1 dùng lại. Đây chỉ là kiểm tra độ ổn định: Fels đã là test của lượt chính, nên chiều này không mù.

| Bước | Chiều chính (val Stockerau → test Fels) | Chiều ngược (val Fels → test Stockerau) |
|---|---|---|
| G1: M2 chọn trên Moscow val + ga val | `lab_hough_ransac` ×1.4 chặt | `hsv_canny_hough` ×1.4 chặt |
| G2: F1 trên ga val, (a) / (b) / (c) | 0.963 / 0.963 / 0.950 → **(a)** (hoà) | 0.776 / **0.788** / 0.764 → **(b) mặc định** |
| Ablation trên ga val | YOLO11m + R + F + P + H | YOLO11n + R + F + P + H |
| **F1 trên ga test** | **0.752** | **0.949** |
| So với gốc cùng M2 | +0.157 (+0.100 đến +0.211) | −0.013 (−0.039 đến 0.000) |

**Nhận xét:**
1. **Khi val là Fels (khó, đông người), G2 chọn tham số mặc định chỉnh tay,** và cả hai cách học từ Moscow đều thua. Điều này khớp với G3 và G4: M2 chọn trên Moscow kém hơn ở ga ngoài trời đông người. Một val cùng miền và đủ khó phân biệt được các ứng viên; Stockerau thì không.
2. **Stockerau là tập test quá dễ:** box GT + vạch tự dò đã đạt F1 1.000, và cấu hình gốc đạt 0.962. Các thành phần R/F/P/H không có gì để sửa ở đây, và chênh lệch −0.013 (một người) nằm trong khoảng tin cậy chạm 0. Chiều này không kiểm chứng được lợi ích của R/F/P/H, chỉ cho thấy chúng không gây hại đáng kể trên ga dễ.
3. **Hai chiều thống nhất ở kết luận về M2:** tham số chọn trên dữ liệu ga ngầm không chuyển tốt sang ga ngoài trời; tham số chỉnh tay (vốn được phát triển trên ảnh RailEye3D) tốt hơn khi val đủ khó để phân biệt.

### 7.7. Demo theo cấu hình v2

- `railguard demo` chạy cấu hình cuối v2. Trang cho chọn so sánh với **cấu hình gốc** hoặc **cấu hình cuối của protocol v1** (M2 chỉnh tay).
- `railguard demo --check` so với dự đoán của G3 trên 310 frame (kết quả ở `outputs/real_eval/demo_check_v2.log`).

## 8. Hạn chế và điểm mở

### 8.1. Đã biết

- **Fels đã được xem khi phân tích lỗi** để thiết kế R/F/P/H. Không tham số nào được chọn trên Fels.
- **L/E của danger_zone là nhãn suy ra** từ polygon, không phải nhãn gốc.
- **Phần chọn end-to-end vẫn dựa vào Stockerau** (37 frame, ít người đứng sát mép), vì danger_zone không có nhãn người.
- **Domain shift:** danger_zone là ga ngầm, ảnh quay bằng điện thoại cầm tay; RailEye3D là ga ngoài trời, camera gắn trên tàu.

### 8.2. Cần xác minh với người đã phát triển M2

- Bộ "Golden 4-image" là ảnh nào? **Nếu có ảnh Fels thì phải bỏ tổ hợp mặc định khỏi lưới.**
- `moscow_1..4` và tập "holdout" thuộc ga nào? Nếu thuộc Avtozavodskaya hoặc Teatralnaya thì bỏ test phụ M2.
- Kievskaya (val) và Arbatskaya (train) đã được dùng khi phát triển M2. Điều này làm bước chọn nghiêng về tổ hợp mặc định, nhưng không làm rò rỉ sang Fels. Báo cáo kèm điểm val khi bỏ Kievskaya.

## 9. Môi trường

| | `.venv` (chính) | `.venv-gpu` (tạo ngày 30/11/2026) |
|---|---|---|
| PyTorch | 2.15.0 (CPU) | 2.14.1 + CUDA 13.0, RTX 4050 Laptop 6 GB |
| ultralytics / OpenCV | 8.4.215 / 4.14.0 | 8.4.215 / 4.14.0 |
| YOLO11m, imgsz 1280 | khoảng 780 ms/frame | khoảng 141 ms/frame |
| Dùng cho | M2 (OpenCV, chỉ CPU), mọi số liệu đã báo cáo, cache YOLO | Train YOLO-seg (G5), các lượt chạy YOLO mới |

- Trên 20 frame Stockerau, YOLO trên GPU cho cùng số box với CPU, nhưng toạ độ lệch tới khoảng 2 px do sai số số học.
- Vì vậy G2 và G3 **dùng lại cache YOLO từ CPU**, để khớp với kết quả trước và với `demo --check`.

Tạo lại môi trường GPU:

```powershell
py -3.11 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv-gpu\Scripts\python.exe -m pip install -e . ultralytics==8.4.215
```

## 10. Tái lập G0

```powershell
# Giải nén (chỉ ảnh, nhãn, split.json) vào data/danger_zone/ — xem DECISIONS.txt
.\.venv\Scripts\python.exe -c "from railguard.danger_zone import load; print(len(load()))"   # 449 ảnh reliable
.\.venv\Scripts\python.exe -m pytest -q
```
