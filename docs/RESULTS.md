# RailGuard: Báo cáo kết quả thực nghiệm

> **CS406 · Xử lý ảnh và Ứng dụng.** Số liệu đo trên RailEye3D và danger_zone ngày 29–30/11/2026.
> Báo cáo gộp v1 + v2 để đọc liền mạch: [BAO_CAO.md](BAO_CAO.md). Chi tiết protocol v2 (vai trò dữ liệu, quy tắc khai báo trước, kết quả từng giai đoạn): [PROTOCOL_V2.md](PROTOCOL_V2.md).
> Mọi quyết định có ghi thời gian, theo đúng thứ tự thực hiện, trong `outputs/real_eval/DECISIONS.txt` (bản sao: [DECISIONS.txt](DECISIONS.txt)).
> Kết quả giai đoạn 1 (chọn ngưỡng detector, mắt cá so với bbox): [RESULTS_PHASE1.md](RESULTS_PHASE1.md).

## 0. Tóm tắt

- **Bài toán.** Từ **một ảnh RGB** chụp bởi camera gắn trên thân tàu, hệ thống: (1) dò vạch an toàn **L** và mép sân ga **E** bằng xử lý ảnh cổ điển (M2); (2) phát hiện người bằng YOLO11; (3) phán từng người là **SAFE / DANGER / UNKNOWN** theo vị trí bàn chân so với L và E.
- **Hai giai đoạn thực nghiệm:**
  - **Giai đoạn phát triển (protocol v1, mục 5–9).** Ngưỡng của M2 do người viết M2 chỉnh tay trên một số ít ảnh. Mọi lựa chọn khác được chọn trên Stockerau (val), chấm trên Fels (test). Fels đã được xem nhiều lần khi phân tích lỗi để thiết kế các thành phần mới, nên đây là kết quả "dev-test".
  - **Protocol v2 (mục 10).** Ngưỡng của M2 được **chọn lại bằng dữ liệu** trên bộ danger_zone (14 ga tàu điện ngầm Moscow, có nhãn vạch), chọn trên val, **khoá code bằng mã băm**, rồi **chấm Fels đúng một lần**. Có thêm một M2 học được (YOLO11n-seg train trên danger_zone) để đối chứng, và một lượt kiểm tra đổi chiều.
- **Đóng góp:**
  1. **Ground truth L/E do nhóm tự gán** cho hai ga RailEye3D: đo trực tiếp sai số của M2 và tách lỗi theo module (bảng 2×2).
  2. **Năm thành phần chỉ dùng một ảnh:** detector lớn hơn (D), lọc bóng phản chiếu (R), phán quyết khi chỉ có L (F), che người trước khi dò vạch (P), ước lượng E theo chiều cao người (H).
  3. **Protocol train/val/test có khai báo trước** cho M2, so sánh ba cách làm M2: chỉnh tay, chọn tham số bằng dữ liệu, và học được.
- **Kết quả trên Fels** (273 frame, 1039 người, 385 người vi phạm):

| Cấu hình | Precision | Recall | **F1** |
|---|---|---|---|
| Gốc: YOLO11n + M2 chỉnh tay | 0.842 | 0.527 | 0.649 |
| Giai đoạn phát triển (v1): YOLO11m + M2 chỉnh tay + R + F + P + H | 0.963 | 0.667 | 0.788 *(dev-test)* |
| **Protocol v2: YOLO11m + M2 chọn trên danger_zone + R + F + P + H** | **0.971** | **0.613** | **0.752** |
| *Trần: box GT + vạch gán tay* | *1.000* | *0.875* | *0.934* |

  - **v2 so với gốc:** +0.103 F1 (khoảng tin cậy 95%: +0.045 đến +0.158). So với gốc dùng cùng M2: +0.157.
  - **v2 so với v1:** −0.037 (−0.073 đến −0.004). Toàn bộ mức giảm đến từ M2 (mục 10.5).
  - **Theo frame, v2:** precision 1.000, recall 0.895, F1 0.945; 16/273 frame không phán được.
- **Phát hiện chính:**
  1. **Detector là nguồn mất F1 lớn nhất** (khoảng 0.17–0.19), gấp 2–4 lần M2 (mục 7). Người bị bỏ sót là người bị che ≥ 50%, và YOLO11l/x cũng không bắt được họ (mục 8.2).
  2. **R + F + P + H hiệu quả với cả hai bộ ngưỡng M2:** +0.140 (v1) và +0.157 (v2) so với cấu hình gốc dùng cùng M2. Bóng phản chiếu trên thân tàu chiếm phần lớn báo động sai, và hai luật hình học R và H loại được gần hết (mục 8, 8.1).
  3. **Học từ ga ngầm không chuyển sang ga ngoài trời (domain shift, mục 10):**
     - M2 học được (YOLO-seg) đạt 0.83 trên test Moscow nhưng không tìm ra vùng ở frame nào của Stockerau;
     - M2 cổ điển với ngưỡng chọn trên Moscow dò vạch đúng ở 49% frame Fels, so với 60% của ngưỡng chỉnh tay.
  4. **Val phải cùng miền và đủ khó.** Stockerau không phân biệt được hai bộ ngưỡng M2 (cùng TP/FP/FN). Khi đổi chiều và dùng Fels (đông người) làm val, quy trình tự chọn ngưỡng chỉnh tay (mục 10.6).

## 1. Hệ thống

```
Ảnh RGB ─► M2 Dò L/E ─────────────┬─ (F) M2 bỏ cuộc → dò riêng L, E := biên ảnh phía đường ray
   │        (P) che box người ◄───┤
   └────► M3 YOLO11: người ───────┴─► (R) lọc bóng phản chiếu ─► M4 Phán SAFE / DANGER / UNKNOWN
                                        (H) khi chỉ có L: E ≈ L + κ·h
```

| Thành phần | Nội dung | Code |
|---|---|---|
| M2 | Mặt nạ màu HSV cho vạch sơn, Canny + Hough, chọn cặp (L, E) theo bằng chứng hai phía. L = mép **phía sân ga** của dải sơn | `boundaries.py` |
| M3 | YOLO11 (COCO pretrained, không train) phát hiện người; điểm chân = tâm cạnh đáy box | `detection.py` |
| M4 | Chân vượt L hoặc vượt E → DANGER; thiếu vùng → UNKNOWN, **không bao giờ mặc định SAFE** | `geometry.py`, `pipeline.py` |
| **D** | Cỡ detector: YOLO11n / s / m / l / x | |
| **R** | Bỏ phát hiện có chân nằm bên kia E quá 0.5 × bề rộng box (ngưỡng cố định từ trước) | `single_image.py` |
| **F** | Khi M2 bỏ cuộc: tìm đường có *bên phía sân ga không có sơn, bên phía đường ray có sơn* (mép `L_safe`); thay E bằng biên ảnh phía đường ray để vẫn phán được "vượt L" | `single_image.py` |
| **P** | Xoá điểm biên nằm trong box người trước bước Hough (cho cả M2 và F) | `boundaries.py` (`person_mask`) |
| **H** | Trong frame dùng F: ước lượng E tại chân từng người là L + κ × chiều cao box (κ = 0.507, trung vị trên nhãn val), rồi áp luật R với E này | `single_image.py` (`drop_reflections_l_only`) |

**Phía đường ray** là thông số lắp đặt camera, không phải hiệu chỉnh: cả hai camera là `front-left`, tàu ở bên phải ảnh.

**Vì sao chỉ dùng một ảnh.** Camera gắn trên tàu, nên mỗi lần dừng ở một ga là một cảnh mới, và hệ thống phải phán đúng ngay từ frame đầu tiên. Gộp thông tin nhiều frame (giữ vạch của frame trước khi frame hiện tại bỏ cuộc) là hướng phát triển (mục 13).

## 2. Dữ liệu và protocol

| | Val | Test |
|---|---|---|
| Ga / sequence | Stockerau / `red-00-00-front-left` | Fels / `red-04-01-front-left` |
| Số frame có nhãn người | 37 | 273 |
| Số người / người vi phạm | 252 / 41 (16%) | 1039 / 385 (37%) |
| Frame có ≥ 6 người | 37/37 | 24/273 |
| Độ phân giải | 1088 × 1920 | 1088 × 1920 |

- Nhãn người: repo chính thức `raileye3d/raileye3d_dataset`, thuộc tính `beyond_safety_line`. Ảnh do tác giả dataset cấp.
- **Không train.** Val và test là **hai ga khác nhau**, chia theo cả sequence nên không có rò rỉ dữ liệu giữa hai tập.
- **Khác biệt giữa hai ga không nằm ở số người mà ở vị trí của họ.** Stockerau cũng đông người, nhưng người đứng xa mép. Ở Fels, khách chen sát cửa tàu và che mép sân ga.

### 2.1. Ground truth cho L/E

RailEye3D không có toạ độ vạch, nên nhóm tự gán bằng công cụ `railguard label-lines` (quy ước trong [labels/lines/README.md](../labels/lines/README.md)).

- Mỗi frame có ba đường: `L_safe` (mép vạch phía sân ga), `L_track` (mép vạch phía đường ray), `E` (mép ngoài của đá viền).
- Gán theo keyframe, nội suy giữa các keyframe, rồi kiểm tra bằng mắt **từng frame có nhãn người**: Stockerau 3 keyframe, 37/37 frame; Fels 1 keyframe, 273/273 frame.
- Công cụ gán không hiển thị box người hay nhãn vi phạm.
- **Kiểm tra chất lượng:** phóng to ảnh gốc 3 lần quanh nhãn ở 6 frame trải đều của Fels. Cả ba đường đều nằm sát mép thật, kể cả ở frame có người che. Khung nhìn ở Fels đủ ổn định để một keyframe là đủ.
- **Chốt nhãn** bằng SHA-256 trước khi chạy bất kỳ đánh giá nào (`outputs/real_eval/labels_frozen.sha256`, bản sao: [labels_frozen.sha256](labels_frozen.sha256)), và kiểm tra lại mã băm trước mỗi lượt chạy.
- Nhãn do **một người** gán; chưa đo sai số giữa hai lần gán (mục 12).

### 2.2. danger_zone (dữ liệu chọn M2 ở protocol v2)

- **Nguồn:** Roboflow "Metro Detection" (xuất ngày 14/11/2026), giấy phép **CC BY 4.0**. 640 ảnh 720×1280 cắt từ 17 video quay bằng điện thoại ở 14 ga tàu điện ngầm Moscow.
- **Nhãn:** polygon "danger-zone" (dải sàn từ mép sân ga tới vạch); L/E được suy ra từ hai cạnh dài của polygon bằng RANSAC. Có 449 ảnh `reliable`.
- **Chia theo ga** (`split.json`):

| Phần | Ga | Ảnh (`reliable`) | Vạch vàng | Trắng/sáng | Dải tối | Đổi màu đá |
|---|---|---|---|---|---|---|
| train | 10 | 445 (336) | 143 | 72 | 121 | 0 |
| val | 2 | 80 (55) | 27 | 0 | 0 | 28 |
| test | 2 | 115 (58) | 25 | 22 | 11 | 0 |

  Số theo loại ranh giới tính trên ảnh `reliable`.
- **Quy ước L khác RailEye3D:** polygon dừng ở **mép phía đường ray** của dải sơn, nên L của danger_zone ứng với `L_track`. M2 được chấm trên danger_zone với quy ước `track_side_edge` (thêm vào ở protocol v2) và trên RailEye3D với `safe_side_edge`.

### 2.3. Vai trò dữ liệu và quy tắc chọn

| | Protocol v1 (giai đoạn phát triển) | Protocol v2 |
|---|---|---|
| Ngưỡng M2 | Chỉnh tay khi viết M2 (Stockerau, vài ảnh Moscow, bộ "Golden 4-image") | Dò lưới trên danger_zone train, chọn trên danger_zone val + Stockerau |
| Phương pháp M2, detector, `conf`, R/F/P/H, κ | Chọn trên Stockerau | Chọn trên Stockerau, theo F1 phát hiện vi phạm |
| Test | Fels, báo cáo cho mọi cấu hình, đã xem khi thiết kế | Fels, **chạy một lần** sau khi khoá code |

- `conf` 0.50 và imgsz 1280 cho YOLO giữ từ giai đoạn 1, chọn trên val ([RESULTS_PHASE1.md](RESULTS_PHASE1.md), mục 5.2).
- Mọi quy tắc chọn đều được ghi kèm thời điểm **trước khi chạy** trong `DECISIONS.txt`.
- **Không có rò rỉ dữ liệu:** mọi tập chia theo ga, và ở protocol v2 không tham số nào được chọn trên Fels. Hạn chế đã biết: Fels từng được xem khi phân tích lỗi để thiết kế R/F/P/H (mục 12).

## 3. Cấu hình

| Tham số | Giá trị |
|---|---|
| Detector | `yolo11n.pt` (gốc), `yolo11s.pt`, `yolo11m.pt` (sha256 `85a76fe8…`, `d5ffc1a6…`), `yolo11l.pt` (`9ebd0e09…`), `yolo11x.pt` (`7bc158aa…`); `conf` 0.50, imgsz 1280, NMS IoU 0.7 |
| M2, protocol v1 | `hsv_canny_hough` (chọn trên val, mục 6), ngưỡng chỉnh tay: Canny 65/145 (ảnh xám) và 35/110 (mặt nạ màu), Hough ngưỡng phiếu = cạnh ngắn/16, độ dài tối thiểu 0.10 × cạnh ngắn; ảnh gốc không tiền xử lý |
| M2, protocol v2 | `lab_hough_ransac`, Canny ×1.4, Hough ngưỡng phiếu = cạnh ngắn/12, độ dài tối thiểu 0.13 × cạnh ngắn (chọn trên danger_zone + Stockerau, mục 10.1) |
| M2 học được (đối chứng) | YOLO11n-seg fine-tune trên danger_zone: tối đa 100 epoch (dừng sớm ở 72, tốt nhất ở epoch 42), imgsz 640, batch 16, optimizer `auto`, augmentation mặc định của Ultralytics; `conf` 0.25 |
| R | ngưỡng 0.5 × bề rộng box, cố định từ trước |
| H | κ = 0.507: trung vị (khoảng cách L→E tại chân) / (chiều cao box) trên 252 người của val, vạch gán tay |
| Ghép người dự đoán với GT | IoU ≥ 0.5, ghép một-một |
| Môi trường | Windows 11, Intel Core i7-12650H, Python 3.11.7, ultralytics 8.4.215, OpenCV 4.14.0. Mọi số liệu trên RailEye3D chạy trên **CPU** (PyTorch 2.15 bản CPU). Riêng việc train YOLO-seg chạy trên GPU RTX 4050 (môi trường `.venv-gpu`, PyTorch 2.14.1 + CUDA 13.0, 17 phút) |
| Thời gian (310 frame, 4 tiến trình) | YOLO11n 41 s, YOLO11s 93 s, YOLO11m 241 s, YOLO11l 695 s, YOLO11x 844 s; M2 khoảng 51–55 s; bộ dò chỉ-L khoảng 0.07 s/frame |

## 4. Cách tính điểm

**Theo người** (chỉ số chính, end-to-end):
- TP: người vi phạm được phán DANGER.
- FN: người vi phạm bị phán SAFE hoặc UNKNOWN, bị detector bỏ sót, hoặc nằm trong frame không có vùng.
- FP: người an toàn bị phán DANGER, hoặc box thừa (không khớp GT nào) bị phán DANGER.

**Theo frame:** frame có ít nhất một người vi phạm là frame cần cảnh báo; frame UNKNOWN bị loại khỏi phép tính.

**Hình học của M2** (`railguard eval-lines`): lấy 50 điểm cách đều trên vạch gán tay và đo khoảng cách vuông góc tới vạch dự đoán.
- `success@τ`: tỉ lệ frame mà cả L và E đều lệch **tối đa** không quá τ px. Frame M2 bỏ cuộc tính là thất bại. Protocol v2 dùng τ = **2.5% bề rộng ảnh** (18 px cho danger_zone, 27.2 px cho RailEye3D) để so sánh được giữa hai bộ dữ liệu.
- IoU vùng Z: tính theo từng hàng ảnh.
- Độ lệch có dấu: dương nghĩa là vạch dự đoán nằm lệch về phía đường ray.

**Khoảng tin cậy 95%:** bootstrap theo khối 10 frame liên tiếp (2000 lần), so sánh cặp trên cùng frame.

> **Mục 5–9: giai đoạn phát triển (protocol v1).** M2 dùng ngưỡng chỉnh tay và mọi lựa chọn dựa trên Stockerau. Số liệu trên Fels ở các mục này là "dev-test", vì Fels đã được xem khi thiết kế. Kết quả chấm Fels một lần theo protocol v2 nằm ở mục 10.

## 5. Đánh giá M2 bằng ground truth

### 5.1. Bảy phương pháp dò vạch

| Phương pháp | Val: bỏ cuộc | Val: ≤ 25 px | Val: IoU | Test: bỏ cuộc | Test: ≤ 10 px | Test: ≤ 25 px | Test: IoU |
|---|---|---|---|---|---|---|---|
| **`hsv_canny_hough`** | **0%** | **89%** | **0.973** | 8.4% | **57%** | **58%** | **0.871** |
| `lab_canny_hough` | 0% | 73% | 0.961 | 8.4% | 59% | 60% | 0.864 |
| `hybrid_region_evidence` | 2.7% | 76% | 0.882 | **5.5%** | 45% | 47% | 0.857 |
| `hsv_hough_cluster` | 10.8% | 57% | 0.779 | 20.9% | 11% | 15% | 0.605 |
| `lab_hough_cluster` | 8.1% | 78% | 0.856 | 26.7% | 11% | 13% | 0.525 |
| `hsv_hough_ransac` | 2.7% | 65% | 0.849 | 23.1% | 4% | 7% | 0.559 |
| `lab_hough_ransac` | 8.1% | 70% | 0.875 | 29.7% | 3% | 3% | 0.459 |

- **Lỗi của M2 phân thành hai cực.** Với `hsv_canny_hough` trên test, sai số trung vị chỉ 1.4 px (L) và 1.0 px (E), nhưng chỉ 58% frame lệch không quá 25 px. Nghĩa là khi dò được thì rất chính xác, còn khi hỏng thì lệch hàng trăm pixel hoặc bỏ cuộc.
- **Các biến thể cluster và RANSAC tệ hơn hẳn trên test:** bỏ cuộc 21–30%, IoU chỉ 0.46–0.61.

### 5.2. Theo mức đông người (test)

| Số người trong frame | Số frame | `hsv_canny_hough`: bỏ cuộc / ≤ 25 px / IoU | `hybrid`: bỏ cuộc / ≤ 25 px / sai số E (trung vị) |
|---|---|---|---|
| 0–2 | 58 | 3.4% / 71% / 0.932 | 1.7% / 69% / 1.0 px |
| 3–5 | 191 | 7.3% / 58% / 0.882 | 5.2% / 45% / 1.0 px |
| ≥ 6 | 24 | **29.2% / 33% / 0.632** | **16.7% / 12% / 42.0 px** |

Ảnh lỗi (`outputs/real_eval/line_eval/renders/`) cho thấy hai kiểu hỏng:
- **E bị kéo chéo qua sân ga** theo đường viền của người đứng hoặc quỳ sát cửa tàu (frame 3120, 3840);
- **bỏ cuộc** khi có người đứng ngay trên mép sân ga (frame 660, 930).

### 5.3. Quy ước vạch

- L do M2 dò lệch trung bình −0.4 px so với `L_safe`, nhưng +4.8 px so với tâm vạch (hybrid, test). M2 đặt L đúng ở mép phía sân ga như thiết kế.
- Trên val, đặt L = `L_safe` hay L = `L_track` cho **cùng** TP/FP/FN, vì val có quá ít người đứng sát vạch. Vì vậy **không thể chọn quy ước hay dung sai quanh vạch một cách hợp lệ** từ dữ liệu hiện có (mục 12).

## 6. Chọn M2 trên val, rồi chấm trên test

| | `hsv_canny_hough` | `hybrid_region_evidence` |
|---|---|---|
| Val: IoU / ≤ 25 px | **0.973 / 89%** | 0.882 / 76% |
| Val: F1 (YOLO11n + vạch tự dò) | **0.962** (bằng vạch gán tay) | 0.935 |
| **Test: F1 (YOLO11n + vạch tự dò)** | 0.649 | **0.694** |
| Test: số frame bỏ cuộc / người vi phạm bị bỏ sót vì frame không có vùng | 23 / 74 | 15 / 38 |
| Test: báo động sai | **38** | 55 |

- Theo quy tắc, `hsv_canny_hough` được chọn vì thắng trên val. Test chỉ được chạy **một lần** sau khi chọn.
- Trên test, `hsv_canny_hough` chính xác hơn khi đưa ra vạch (ít báo động sai hơn), nhưng **bỏ cuộc nhiều hơn**, mà lại bỏ cuộc đúng ở các frame có nhiều người vi phạm. Chỉ số hình học tính mỗi frame như nhau; F1 thì tính theo người, nên một frame đông người bị bỏ cuộc làm mất nhiều người vi phạm cùng lúc.
- Val không có những frame mà mép sân ga bị người che, nên không phát hiện được điểm yếu này.
- Lựa chọn **được giữ nguyên**, không đổi lại theo kết quả test. Con số 0.694 của hybrid chỉ để tham chiếu: hybrid đã được chạy trên test từ giai đoạn 1.

## 7. Bảng 2×2: lỗi nằm ở module nào

Bốn ô dùng chung tập frame, chung kết quả YOLO11n và chung kết quả M2 (lệnh `railguard eval-factorial`).

**Test, M2 = `hsv_canny_hough` (đã chọn):**

| | Vạch gán tay | Vạch tự dò |
|---|---|---|
| **Box GT** | 0.934 (P 1.00 / R 0.88) | 0.817 (P 0.97 / R 0.70) |
| **YOLO11n** | 0.743 (P 0.86 / R 0.65) | 0.649 (P 0.84 / R 0.53) |

| Phần F1 bị mất do… | `hsv_canny_hough` | `hybrid` (tham chiếu) |
|---|---|---|
| M2, với box GT | 0.116 (0.050 – 0.197) | 0.068 (0.030 – 0.109) |
| M2, với YOLO | 0.095 (0.041 – 0.153) | 0.049 (0.016 – 0.085) |
| **Detector**, với vạch gán tay | **0.190** (0.136 – 0.244) | **0.190** (0.136 – 0.244) |
| **Detector**, với vạch tự dò | **0.169** (0.104 – 0.233) | **0.171** (0.118 – 0.227) |

- **Detector là nguồn mất F1 lớn nhất.** Kể cả khi có vạch hoàn hảo, YOLO11n chỉ đạt 0.743.
- **Trần của bài toán là 0.934, không phải 1.0.** Dù box và vạch đều đúng, vẫn còn 48 người vi phạm bị phán SAFE. Họ đứng sát vạch về phía sân ga; phần này đến từ quy ước của nhãn và cách lấy điểm chân, không phải lỗi của M2 hay detector.
- **Trên val**, cả bốn ô đều có F1 từ 0.935 trở lên, và các chênh lệch đều có khoảng tin cậy chạm 0.

## 8. Ablation các thành phần chỉ dùng một ảnh

Lệnh `railguard ablation`: 33 cấu hình × 2 tập, M2 = `hsv_canny_hough`. Bảng đầy đủ trong `outputs/real_eval/ablation/ablation.md`.

| Cấu hình | F1 val | F1 test | P test | R test | FP test | Frame không có vùng (test) |
|---|---|---|---|---|---|---|
| *Box GT + vạch gán tay (trần)* | 1.000 | 0.934 | 1.000 | 0.875 | 0 | 0 |
| YOLO11n + vạch gán tay | 0.962 | 0.743 | 0.860 | 0.654 | 41 | 0 |
| YOLO11n + vạch gán tay + R | 0.962 | 0.786 | 0.984 | 0.654 | 4 | 0 |
| YOLO11m + vạch gán tay | 0.963 | 0.735 | 0.771 | 0.701 | 80 | 0 |
| YOLO11m + vạch gán tay + R | 0.963 | 0.813 | 0.968 | 0.701 | 9 | 0 |
| Box GT + vạch tự dò | 1.000 | 0.818 | 0.975 | 0.704 | 7 | 23 |
| Box GT + vạch tự dò + F | 1.000 | 0.878 | 0.978 | 0.797 | 7 | 7 |
| **YOLO11n + vạch tự dò (gốc)** | 0.962 | 0.649 | 0.842 | 0.527 | 38 | 23 |
| YOLO11n + R | 0.962 | 0.676 | 0.966 | 0.519 | 7 | 23 |
| YOLO11n + R + F | 0.962 | 0.728 | 0.950 | 0.590 | 12 | 7 |
| YOLO11m + vạch tự dò | 0.963 | 0.653 | 0.775 | 0.564 | 63 | 23 |
| YOLO11m + P | 0.923 | 0.591 | 0.782 | 0.475 | 51 | 45 |
| YOLO11m + F | 0.963 | 0.696 | 0.768 | 0.636 | 74 | 7 |
| YOLO11m + R | 0.963 | 0.705 | 0.964 | 0.556 | 8 | 23 |
| YOLO11m + R + F | 0.963 | 0.749 | 0.927 | 0.629 | 19 | 7 |
| **YOLO11m + R + F + P (cuối)** | 0.963 | **0.755** | 0.868 | 0.667 | 39 | 3 |

**Từng thành phần đóng góp gì (đọc trên test):**
- **R (lọc bóng phản chiếu)** cải thiện precision mạnh nhất. Với vạch gán tay, báo động sai giảm 80 → 9 (YOLO11m) và 41 → 4 (YOLO11n), mà recall không đổi.
- **F (phán quyết khi chỉ có L)** cải thiện recall mạnh nhất. Số frame không có vùng giảm 23 → 7, F1 tăng khoảng +0.04 đến +0.06. Bộ dò chỉ-L rất chính xác: ở 42 frame test dùng fallback, sai số lớn nhất có trung vị 4.0 px, frame tệ nhất 5.9 px (trên val: 2.4 px).
- **P (che người) chỉ có lợi khi đi cùng F.**
  - Dùng một mình thì **làm hại**: số frame bỏ cuộc tăng 23 → 45, vì che người cũng xoá mất bằng chứng của mép E.
  - Đi cùng F thì có lợi: bộ dò L tìm được vạch ở nhiều frame hơn (frame dùng fallback 16 → 33–42, tuỳ detector), F1 tăng thêm khoảng +0.006 đến +0.030.
- **D (detector lớn hơn) chỉ có ích khi đã có R.** YOLO11m bắt được nhiều người hơn (recall với vạch gán tay 0.654 → 0.701), nhưng cũng bắt được nhiều bóng phản chiếu hơn (FP 41 → 80). Không có R, YOLO11m gần như không hơn YOLO11n (0.653 so với 0.649).

### 8.1. H: ước lượng E khi chỉ có L

**Vấn đề.** Ở cấu hình YOLO11m + R + F + P, 32/39 báo động sai trên test là box thừa trong frame dùng fallback. Ở các frame đó E là biên ảnh nên R không hoạt động. Xem ảnh thì 27/32 box là bóng phản chiếu của hành khách trên thân tàu.

**Ý tưởng.** Do phối cảnh, khoảng cách L→E trong ảnh và chiều cao người đứng ở cùng độ sâu co giãn cùng tỉ lệ. Vì vậy tỉ số (L→E tại chân) / (chiều cao box) gần như là một hằng số vật lý của sân ga:

| | Trung vị | 10% – 90% |
|---|---|---|
| Val (Stockerau), theo chiều cao box | **0.507** | 0.44 – 0.55 |
| Test (Fels), theo chiều cao box | 0.452 | 0.40 – 0.51 |
| Val, theo bề rộng box (để so sánh) | 1.60 | 1.12 – 2.25 |

Chiều cao ổn định hơn bề rộng nhiều, vì bề rộng box thay đổi theo tư thế và hướng người. Lấy κ = 0.507 **từ val**. Trong frame dùng fallback, H loại người có chân vượt L quá κ·h + 0.5·w; đây chính là luật R với E ước lượng. Với box GT, trên val H không loại nhầm người nào.

**Kết quả** (test, YOLO11m):

| Cấu hình | F1 | P | R | TP/FP/FN |
|---|---|---|---|---|
| R + F + P | 0.755 | 0.868 | 0.667 | 257/39/128 |
| **R + F + P + H** | **0.788** | **0.963** | 0.667 | 257/10/128 |

- H loại 29 báo động sai mà **không mất TP nào**: +0.034 F1 (95% CI +0.021 đến +0.049).
- Hiệu quả tương tự với YOLO11n (0.734 → 0.746, FP 17 → 7).
- Trên val chỉ có 3 frame dùng fallback và không có bóng phản chiếu, nên H hoà và được giữ theo quy tắc "hoà thì giữ".

**Độ nhạy theo κ** (chỉ để báo cáo, không dùng để chọn):

| κ | 0.35 | 0.40 | 0.45 | **0.507** (val) | 0.55 | 0.60 | 0.70 | không có H |
|---|---|---|---|---|---|---|---|---|
| F1 test | 0.783 | 0.788 | 0.788 | **0.788** | 0.787 | 0.785 | 0.767 | 0.755 |
| TP / FP test | 254 / 10 | 257 / 10 | 257 / 10 | 257 / 10 | 257 / 11 | 257 / 13 | 257 / 28 | 257 / 39 |

Kết quả phẳng trong khoảng κ từ 0.40 đến 0.60, và mọi giá trị κ thử đều tốt hơn khi không có H. κ quá nhỏ bắt đầu loại nhầm người thật (TP 257 → 254); κ quá lớn thì để lọt bóng phản chiếu. Vì vậy kết quả không phụ thuộc vào việc chọn κ thật chính xác, và khác biệt κ giữa hai ga (0.51 so với 0.45) không ảnh hưởng.

### 8.2. Detector lớn hơn: YOLO11l và YOLO11x

**Động cơ.** Sau H, 66/128 FN trên test là người vi phạm bị detector bỏ sót (mục 9.1). Thử nghiệm này kiểm tra xem dùng model COCO lớn hơn (vẫn không train) có bắt được họ không. Quy tắc chọn được khai báo trước và giữ nguyên.

| Detector | F1 val (vạch gán tay) | Test: recall detector | Test: box thừa | Test F1 (vạch gán tay + R) | **Test F1 (cấu hình đầy đủ R+F+P+H)** |
|---|---|---|---|---|---|
| YOLO11n | 0.962 | 0.794 | 62 | 0.786 | 0.746 |
| YOLO11m | 0.963 | 0.842 | 125 | **0.813** | **0.788** |
| YOLO11l | 0.938 | 0.837 | 132 | 0.802 | 0.781 |
| YOLO11x | 0.963 | 0.843 | 150 | 0.802 | 0.764 |

- Val vẫn chọn **YOLO11m** (hoà với x, lấy model nhỏ hơn). Cấu hình cuối không đổi.
- **Kết quả âm:** từ m lên x, recall của detector gần như không đổi (0.842 so với 0.843), nhưng số box thừa tăng 125 → 150. YOLO11x bắt thêm nhiều bóng phản chiếu hơn, và trong frame fallback có những bóng mà R và H vẫn không loại được (FP 10 → 19).
- **Nguyên nhân: người bị bỏ sót là người bị che nặng, không phải người khó nhận dạng.**

| Độ che khuất (nhãn RailEye3D) | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Người vi phạm | 208 | 57 | 65 | 48 | 7 |
| Bị YOLO11m bỏ sót | 1 | 1 | 18 | **41** | **7** |

  - YOLO11m và YOLO11x bỏ sót **65 người trùng nhau** (trên tổng 68 và 72).
  - Chỉ 10/68 người bị sót có một box YOLO chồng một phần lên họ (box nằm trong box GT, nhưng IoU < 0.5 vì box GT vẽ toàn thân). Những người còn lại không có box nào gần.
  - Những người này đứng sau người khác ở cửa tàu, nên phần nhìn thấy quá ít để detector COCO nhận ra. Tăng cỡ model không thay đổi được điều đó.

## 9. Chọn cấu hình cuối trên val

| Bước | Val | Quyết định |
|---|---|---|
| D (F1 val, vạch gán tay) | YOLO11n 0.962, YOLO11s 0.950, YOLO11m 0.963, YOLO11l 0.938, YOLO11x 0.963 | YOLO11m (hoà với x, lấy model nhỏ hơn) |
| R | 0.963 → 0.963 | giữ (hoà) |
| F | 0.963 → 0.963 | giữ (hoà) |
| P | 0.963 → 0.963 | giữ (hoà) |
| H | 0.963 → 0.963 | giữ (hoà) |

**Kết quả trên test của cấu hình cuối:** F1 **0.788**, hơn cấu hình gốc +0.140 (95% CI +0.105 đến +0.173). Trên val, chênh lệch là +0.001 (95% CI 0.000 đến +0.006).

Phải đọc kết quả này cùng ba lưu ý:
- YOLO11m thắng trên val chỉ nhờ hơn **1 người**.
- R, F, P và H đều **hoà** trên val và được giữ theo quy tắc "hoà thì giữ" đã khai báo trước. Thực chất lựa chọn dựa vào lý do thiết kế (rút ra từ phân tích lỗi trên Fels) nhiều hơn là bằng chứng từ val.
- Cấu hình được chọn trùng với cấu hình tốt nhất trên test. Điều này không được dùng để chọn, nhưng cũng không phải bằng chứng độc lập.

### 9.1. Lỗi còn lại của cấu hình cuối (test)

| | Box GT | YOLO11m (+ R) |
|---|---|---|
| **Vạch gán tay** | 0.934 | 0.813 |
| **Vạch tự dò (+ F, + P, + H)** | 0.878 (không có P) | **0.788** |

| FN (128) | Số | FP (10) | Số |
|---|---|---|---|
| Detector bỏ sót (người bị che khuất) | 66 | Box thừa trong frame bình thường | 4 |
| **R loại nhầm người thật** vì E dò sai | 10 | | |
| Phán SAFE, chân sát vạch phía sân ga | 39 | Box thừa trong frame dùng fallback (sau H) | 3 |
| Frame vẫn không có vùng | 12 | Người an toàn bị phán DANGER | 3 |
| Chân nằm ngoài ảnh | 1 | | |

**R loại nhầm người thật.** Trên test, R loại 17 người thật (10 người vi phạm, 7 người an toàn) ở 6 frame (930, 2385, 2745, 3345, 3420, 3795). Trong cả 6 frame, M2 có trả về vùng nhưng E bị đặt lệch vào phía sân ga, thường do có người quỳ hoặc cúi sát cửa tàu che mép thật (xem ảnh mẫu 6 trong demo). Chân của người thật khi đó nằm "bên kia E" nên bị coi là bóng phản chiếu. Đây là cái giá của R: khi E đúng, R chỉ loại bóng phản chiếu (với vạch gán tay, R giữ nguyên recall), còn khi E sai, R khuếch đại lỗi của M2. H không loại nhầm người nào, vì E của H được ước lượng từ L, mà L do bộ dò chỉ-L đặt rất chính xác (mục 8).

## 10. Protocol v2: chọn M2 bằng dữ liệu, chấm Fels một lần

**Vì sao cần.** Ngưỡng của M2 ở giai đoạn phát triển được chỉnh tay trên vài ảnh, không qua quy trình train/val kiểm chứng được. Protocol v2 chọn lại chúng trên danger_zone, chọn phần còn lại trên Stockerau, khoá code bằng mã băm, rồi chấm Fels đúng một lần. Chi tiết và các quy tắc khai báo trước ở [PROTOCOL_V2.md](PROTOCOL_V2.md).

| Vai trò | Dò vạch (M2) | Phát hiện người và phán quyết |
|---|---|---|
| Train | danger_zone, 10 ga (336 ảnh) | — (YOLO pretrained) |
| Val | danger_zone, 2 ga (55 ảnh) + Stockerau (37 frame) | Stockerau |
| **Test** | **Fels** (273 frame) | **Fels** (1039 người) |

### 10.1. G1: dò lưới ngưỡng M2 cổ điển

- **Lưới:** 7 phương pháp × 3 hệ số Canny {0.7, 1.0, 1.4} × 3 mức Hough {lỏng, mặc định, chặt} = 63 tổ hợp.
- **Quy tắc:** lấy top 5 trên train theo `success@2.5%`; chọn theo trung bình (Moscow val, Stockerau).

| Hạng train | Tổ hợp | Train | Moscow val | Stockerau | Điểm val |
|---|---|---|---|---|---|
| 3 | **`lab_hough_ransac`, ×1.4, chặt** | 0.345 | 0.382 | 0.811 | **0.5963** |
| 1 | `hsv_hough_ransac`, ×1.4, mặc định | 0.351 | 0.327 | 0.865 | 0.5961 |
| 2 | `lab_hough_cluster`, ×1.4, chặt | 0.348 | 0.291 | 0.865 | 0.5779 |
| 39 | *Ngưỡng chỉnh tay (`hsv_canny_hough`, ×1.0, mặc định)* | | | | không vào top 5 |

- **Trên Moscow, mọi tổ hợp đều yếu** (tốt nhất 35%). Với ranh giới dải tối, gần như không tổ hợp nào làm được (khoảng 2%), vì M2 tìm vạch theo màu sơn. Với vạch trắng thì khoảng 72–75%, vạch vàng khoảng 41–45%.
- **Tổ hợp được chọn thắng sát nút,** chênh khoảng một ảnh.

### 10.2. G1b: M2 học được (YOLO11n-seg)

- **Train:** chỉ trên danger_zone (445 ảnh), không dùng ảnh RailEye3D nào. Từ mask ra L/E: lấy biên trái và phải của mask theo từng hàng, fit RANSAC.
- **Kiểm tra bước hậu xử lý:** với mask đúng hoàn toàn (polygon nhãn), `success@τ` đạt 0.99–1.00. Mọi sai số vì vậy đến từ model.

| | Moscow val | Moscow test | Stockerau |
|---|---|---|---|
| `success@2.5%` | 0.673 | **0.828** | **0.000** (không có vùng ở 37/37 frame) |
| IoU vùng | 0.931 | 0.908 | 0 |

- Trong cùng miền, model học được **tốt hơn hẳn** M2 cổ điển (IoU 0.91; M2 cổ điển chỉ tốt nhất 35% `success@τ` trên Moscow).
- **Sang ga ngoài trời thì thất bại hoàn toàn.** Model chỉ cho mask với độ tin cậy 0.10–0.31, và mask nằm ở **khe tối giữa mép sân ga và thân tàu**, không phải ở dải sàn có vạch. Đây là domain shift (ga ngầm, camera cầm tay → ga ngoài trời, camera gắn tàu), không phải lỗi hậu xử lý.

### 10.3. G2: chọn M2 cho pipeline trên Stockerau

Tiêu chí: F1 phát hiện vi phạm theo người, với YOLO11m + R + F + P + H. Quy tắc được sửa và khai báo trước khi G1 tới bước val.

| Ứng viên | F1 Stockerau | TP / FP / FN |
|---|---|---|
| **(a) M2 chọn ở G1** | **0.963** | 39 / 1 / 2 |
| (b) Ngưỡng chỉnh tay | 0.963 | 39 / 1 / 2 |
| (c) M2 học được (mọi frame qua F) | 0.950 | 38 / 1 / 3 |

- (a) và (b) hoà, nên chọn (a) theo quy tắc (ưu tiên lựa chọn dựa trên nhiều dữ liệu hơn).
- **Ablation trên Stockerau với M2 mới** cho cùng cấu trúc: YOLO11m + R + F + P + H.
- **Khoá code:** mã băm `8282b9999b6f28f2` của `railguard/*.py` + `g2.json`, ghi vào `DECISIONS.txt` trước G3.

### 10.4. G3: kết quả trên Fels (chạy một lần)

| Cấu hình trên Fels | Precision | Recall | **F1** | TP / FP / FN |
|---|---|---|---|---|
| Gốc: YOLO11n + M2 chỉnh tay | 0.842 | 0.527 | 0.649 | 203 / 38 / 182 |
| Gốc: YOLO11n + M2 chọn trên Moscow | 0.796 | 0.475 | 0.595 | 183 / 47 / 202 |
| v1: YOLO11m + M2 chỉnh tay + R + F + P + H | 0.963 | 0.667 | 0.788 | 257 / 10 / 128 |
| **v2: YOLO11m + M2 chọn trên Moscow + R + F + P + H** | **0.971** | **0.613** | **0.752** | 236 / 7 / 149 |
| *Trần: box GT + vạch gán tay* | *1.000* | *0.875* | *0.934* | 337 / 0 / 48 |

| Cấu hình v2 so với | Chênh F1 | Khoảng tin cậy 95% |
|---|---|---|
| Gốc dùng cùng M2 (YOLO11n) | +0.157 | +0.100 đến +0.211 |
| Gốc dùng cùng M2 và cùng detector (YOLO11m; baseline của BAO_CAO, F1 0.601) | +0.151 | +0.094 đến +0.204 |
| Gốc với M2 chỉnh tay | +0.103 | +0.045 đến +0.158 |
| v1 (M2 chỉnh tay) | **−0.037** | −0.073 đến −0.004 |

- **Theo frame:** precision 1.000, recall 0.895, F1 0.945; 16/273 frame UNKNOWN (v1: 9).
- **Hình học M2 trên Fels:**

| M2 | `success@27.2 px` | Bỏ cuộc | IoU |
|---|---|---|---|
| Chọn trên Moscow | 0.487 | 14.7% | 0.773 |
| Chỉnh tay | 0.601 | 8.4% | 0.871 |

- **Bảng 2×2 với M2 v2:** box GT + vạch gán tay 0.934; box GT + vạch tự dò 0.728 (0.863 khi có F); YOLO11m + vạch gán tay + R 0.813. Detector vẫn là nguồn mất F1 lớn nhất.

### 10.5. G4: phân tích lỗi trên Fels

| FN | v2 | v1 | FP | v2 | v1 |
|---|---|---|---|---|---|
| Detector bỏ sót (người bị che khuất) | 63 | 66 | Box thừa, frame có vùng M2 | 3 | 4 |
| Phán SAFE (đứng sát vạch hoặc vạch lệch) | 42 | 39 | Box thừa, frame dùng fallback | 3 | 3 |
| **R loại nhầm người thật (E dò sai)** | **25** | 10 | Người an toàn bị phán DANGER | 1 | 3 |
| Frame không có vùng | 18 | 12 | | | |
| Chân ngoài ảnh | 1 | 1 | | | |
| **Tổng** | **149** | **128** | **Tổng** | **7** | **10** |

- **Mức giảm so với v1 hoàn toàn đến từ M2:** TP giảm 21, gồm 15 người do R loại nhầm (E dò sai thường hơn) và 6 người ở frame không có vùng.
- **Theo frame:** M2 v2 sai ở 53 frame mà M2 chỉnh tay làm đúng, và chỉ đúng ở 22 frame mà M2 chỉnh tay làm sai. M2 v2 kém hơn ở mọi mức đông người; với frame từ 6 người trở lên, nó bỏ cuộc 37.5% so với 29.2%.
- **Giải thích:** ngưỡng Canny cao (×1.4) và Hough chặt cần đoạn cạnh dài và rõ. Ở Moscow, ranh giới dài và tương phản cao, nên ngưỡng cao lọc được nhiễu. Ở Fels, mép sân ga bị người che thành từng đoạn ngắn, nên ngưỡng cao làm mất bằng chứng: M2 bỏ cuộc, hoặc đặt E lệch vào sân ga khiến R loại nhầm người thật.
- **Ảnh minh hoạ** (`outputs/real_eval/g4/renders/`): đúng (1785, 3345), lỗi một phần (1590, 1605), sai hẳn (3510, 3825), M2 v2 tệ hơn v1 (1635, 3660).

### 10.6. G5: đổi chiều (val Fels, test Stockerau)

Cùng các quy tắc như lượt chính. Đây chỉ là kiểm tra độ ổn định: Fels đã là test của lượt chính, nên chiều này không mù.

| Bước | Chiều chính (val Stockerau → test Fels) | Chiều ngược (val Fels → test Stockerau) |
|---|---|---|
| G1: M2 chọn trên Moscow val + ga val | `lab_hough_ransac` ×1.4 chặt | `hsv_canny_hough` ×1.4 chặt |
| G2: F1 trên ga val, (a) / (b) / (c) | 0.963 / 0.963 / 0.950 → (a), do hoà | 0.776 / **0.788** / 0.764 → **(b) chỉnh tay** |
| Cấu hình cuối chọn trên val | YOLO11m + R + F + P + H | YOLO11n + R + F + P + H |
| **F1 trên ga test** | **0.752** | **0.949** |
| So với gốc cùng M2 | +0.157 (+0.100 đến +0.211) | −0.013 (−0.039 đến 0.000) |

- **Khi val là Fels (khó, đông người), quy trình tự chọn ngưỡng chỉnh tay,** và cả hai cách học từ Moscow đều thua. Kết quả này khớp với G3 và G4.
- **Stockerau là tập test quá dễ:** box GT + vạch tự dò đã đạt 1.000 và cấu hình gốc đạt 0.962. Chiều này không kiểm chứng được lợi ích của R/F/P/H; nó chỉ cho thấy các thành phần đó không gây hại đáng kể trên ga dễ (chênh một người, khoảng tin cậy chạm 0).

### 10.7. Điểm chân: tâm đáy box hay mắt cá (trên pipeline cuối v2)

Giai đoạn 1 so sánh hai cách lấy điểm chân với YOLO11n và chưa có R/F/P/H; khi đó hai cách ngang nhau (Fels 0.694 so với 0.693, [RESULTS_PHASE1.md](RESULTS_PHASE1.md)). Phép so sánh được chạy lại trên **pipeline cuối v2** (M2 v2 + P + F + R + H, `conf` 0.50, imgsz 1280, CPU) với YOLO11m-Pose. Quy tắc khai báo trước: chọn theo F1 trên Stockerau, hoà thì giữ tâm đáy box; Fels chỉ báo cáo.

| Điểm chân | F1 Stockerau (val) | P Fels | R Fels | **F1 Fels** | Δ F1 Fels so với bbox (CI 95%) |
|---|---|---|---|---|---|
| **Tâm đáy box YOLO11m (cấu hình cuối)** | 0.963 | 0.971 | 0.613 | 0.752 | — |
| Box từ YOLO11m-Pose + YOLO11m, tâm đáy box (đối chứng) | 0.963 | 0.957 | 0.634 | 0.763 | +0.011 (−0.003 đến +0.028) |
| Mắt cá (độ tin cậy ≥ 0.35), thiếu thì dùng tâm đáy box | 0.963 | 0.955 | 0.655 | 0.777 | +0.025 (+0.007 đến +0.046) |
| Mắt cá, thiếu thì UNKNOWN | 0.962 | 0.987 | 0.608 | 0.752 | +0.001 (−0.022 đến +0.028) |

- **Theo quy tắc, giữ tâm đáy box:** Stockerau không phân biệt được các cách (hoà 0.963). Biến thể tâm đáy box cho lại đúng 0.752 của G3, xác nhận phép so sánh dùng đúng pipeline.
- **Trên Fels, mắt cá + fallback hơn +0.025 F1** và khoảng tin cậy không chứa 0. Khoảng +0.011 đến từ việc pose tìm thêm người (det recall 0.805 → 0.814), phần còn lại (+0.014) từ vị trí mắt cá chính xác hơn tâm đáy box. Đây là kết quả test, **không dùng để đổi cấu hình**.
- **Mắt cá, thiếu thì UNKNOWN** tăng precision (0.987) nhưng mất recall; F1 không đổi.
- So với giai đoạn 1: khi R/H đã loại phần lớn bóng phản chiếu và vạch tốt hơn, sai số vị trí bàn chân trở thành nguồn lỗi đáng kể, nên mắt cá có ích hơn.
- Code: [footpoint_eval.py](../railguard/footpoint_eval.py); kết quả: `outputs/real_eval/footpoint_v2/`.

### 10.8. Cổ điển hay học được? So sánh theo từng ga

**Câu hỏi:** giữa M2 cổ điển (a: ngưỡng chọn trên danger_zone, b: ngưỡng chỉnh tay) và M2 học được (c: YOLO11n-seg), cách nào cho kết quả cao hơn, và có tuỳ theo ga không? `success@τ` với τ = 2.5% bề rộng ảnh, tính riêng từng ga.

| Bộ dữ liệu | Ga | Loại ranh giới | Số ảnh | (a) Cổ điển, ngưỡng chọn bằng dữ liệu | (b) Cổ điển, ngưỡng chỉnh tay | (c) Học được (YOLO11n-seg) | Tốt nhất |
|---|---|---|---|---|---|---|---|
| danger_zone val | Kievskaya | đổi màu đá | 28 | 0.321 | 0.214 | **0.357** | (c), sát nút |
| danger_zone val | Sretensky_boulevard | sơn vàng | 27 | 0.444 | 0.370 | **1.000** | (c) |
| danger_zone test | Avtozavodskaya | sơn vàng | 25 | 0.000 | 0.000 | **1.000** | (c) |
| danger_zone test | Teatralnaya | dải sáng / dải tối | 33 | 0.000 | 0.000 | **0.697** | (c) |
| RailEye3D val | Stockerau | sơn trắng | 37 | 0.811 | **0.946** | 0.000 | (b) |
| RailEye3D test | Fels | sơn vàng | 273 | 0.487 | **0.601** | 0.000 | (b) |

**Dò vạch trên danger_zone theo đúng quy trình train / val / test** (chia theo ga; số ảnh dò đúng / số ảnh có nhãn tin cậy):

| Phần | Số ga | (a) Cổ điển, ngưỡng chọn bằng dữ liệu | (b) Cổ điển, ngưỡng chỉnh tay | (c) Học được (YOLO11n-seg) |
|---|---|---|---|---|
| Train | 10 | 0.345 (116/336) | 0.286 (96/336) | 0.988 (332/336) |
| Val | 2 | 0.382 (21/55) | 0.291 (16/55) | 0.673 (37/55) |
| **Test** | **2** | **0.000 (0/58)** | **0.000 (0/58)** | **0.828 (48/58)** |

- Số liệu train chỉ để tham khảo: (c) được train trên các ga này, còn (a) được giữ vào top 5 dựa trên chúng.
- **Trên 2 ga test chưa dùng để chọn gì, bộ dò học được dò đúng 83% ảnh, bộ dò cổ điển không dò đúng ảnh nào.** Bộ dò cổ điển cũng chỉ đạt 29–38% ngay trên train và val: ở ga ngầm, nó yếu ở mọi phần dữ liệu, không riêng tập test.
- Bộ dò học được giảm từ 0.988 (train) xuống 0.673–0.828 (val/test) nhưng vẫn cao, nghĩa là nó tổng quát tốt sang **ga ngầm mới**. Sang ga ngoài trời thì nó thất bại hoàn toàn (bảng theo ga ở trên).

| F1 phát hiện vi phạm (YOLO11m + R + F + P + H) | (a) | (b) | (c) |
|---|---|---|---|
| Stockerau | 0.963 | 0.963 | 0.950 |
| Fels | 0.752 | **0.788** | 0.764 |

- **Không có cách nào tốt nhất ở mọi ga.**
  - Ở **ga ngầm Moscow** (cùng miền với dữ liệu train), bộ dò học được thắng ở cả 4 ga, gồm hai ga test chưa dùng để chọn gì: 1.000 và 0.697, trong khi bộ dò cổ điển gần như không dò đúng ảnh nào.
  - Ở **ga ngoài trời RailEye3D**, bộ dò học được không dò đúng frame nào; bộ dò cổ điển thắng.
- **Vì sao bộ dò cổ điển thua ở Moscow:** nó tìm vạch theo màu sơn và cạnh thẳng dài. Ở ga ngầm, ranh giới có khi là dải tối hoặc đổi màu đá; ảnh quay bằng điện thoại cầm tay nên góc nhìn và bố cục thay đổi theo từng video. Ngay cả ở Avtozavodskaya (sơn vàng), bộ dò cổ điển bỏ cuộc ở 80–88% ảnh.
- **Vì sao bộ dò học được thua ở RailEye3D:** nó chỉ học từ ga ngầm. Ở ga ngoài trời, camera gắn trên thân tàu nhìn dọc sân ga, và mask của nó rơi vào khe tối giữa mép sân ga và thân tàu (mục 10.2).
- **Giữa hai bộ ngưỡng cổ điển:** ngưỡng chọn trên Moscow thắng ở hai ga val Moscow (nơi nó được chọn), nhưng ngưỡng chỉnh tay thắng ở cả hai ga ngoài trời.
- **F1 phát hiện vi phạm chênh ít hơn độ chính xác của vạch,** nhờ luật F: khi không tìm được vạch đầy đủ, hệ thống vẫn dò riêng L để phán. Ví dụ với (c), gần như mọi frame của RailEye3D đều đi qua F (Fels: chỉ 8/273 frame có vùng từ mask), nên F1 0.764 thực chất là F1 của luật F.
- **Trả lời câu hỏi:** cách nào cho kết quả cao hơn **tuỳ vào ga**, cụ thể là ga đó có giống dữ liệu dùng để train hoặc chọn tham số hay không. Muốn chọn đúng cho một loại ga, cần một tập val **cùng loại ga** đó. Đây cũng là lý do hệ thống cuối dùng bộ dò cổ điển: dữ liệu học được duy nhất (Moscow) khác miền với ga đích (ngoài trời).

*Các bảng này chỉ để báo cáo, không dùng để chọn hay đổi cấu hình (khai báo trước trong `DECISIONS.txt`). Hai ga test Moscow được dùng lần đầu ở đây. Ngưỡng chỉnh tay (b) được đặt khi viết bộ dò vạch, có xem một số ảnh Moscow (trong đó có Kievskaya), nên (b) trên Moscow có thể lạc quan. Bảng theo ga không gồm ga train của danger_zone vì (c) đã được train trên đó. Code: [station_compare.py](../railguard/station_compare.py).*
Kết quả: `outputs/real_eval/station_compare/` (`summary.csv` theo ga, `splits.csv` theo train/val/test, `frames.csv` từng ảnh).

## 11. Demo

```powershell
.\.venv\Scripts\python.exe -m railguard demo          # http://127.0.0.1:8502/, khoảng 1–2 s mỗi ảnh trên CPU
.\.venv\Scripts\python.exe -m railguard demo --check  # chạy lại pipeline của demo trên 310 frame val/test
```

- **Luồng xử lý:** tải ảnh lên (hoặc chọn ảnh mẫu) → chọn phía đường ray → bấm **Phân tích**. Trang hiển thị:
  - kết luận của frame (CẢNH BÁO / AN TOÀN / KHÔNG XÁC ĐỊNH), kèm nhãn RailEye3D của ảnh mẫu;
  - ảnh kết quả của cấu hình cuối v2, đặt cạnh **cấu hình gốc** hoặc **cấu hình cuối v1** (tuỳ chọn);
  - từng bước trung gian kèm thời gian: số box, M2 dò được hay phải dùng F, số bóng phản chiếu bị loại bởi R hoặc H, và phán quyết;
  - bảng kết luận cho từng người.
- **Demo chạy đúng code của báo cáo.** Bước dò vạch dùng chung hàm `estimate_zone_single` ([final_pipeline.py](../railguard/final_pipeline.py)) với lượt đánh giá. `demo --check` chạy lại cả YOLO và **khớp với G3 ở 310/310 frame** (số DANGER, số SAFE và nguồn vùng).
- **Tám ảnh mẫu:**
  1. chạy đúng;
  2. R loại bóng phản chiếu;
  3. đông người: M2 bỏ cuộc → F + H;
  4. v2 tốt hơn v1: v2 dò được E nên R loại bóng, v1 phải dùng F và H bỏ sót bóng;
  5. **v2 kém hơn v1** (lỗi chính ở G4): E dò sai, R loại nhầm người thật;
  6. ngược lại: v1 loại nhầm người quỳ ở mép, v2 dùng F bắt được 2/5;
  7. **thất bại:** 6 người che kín mép, không dò được vạch → UNKNOWN (không báo SAFE);
  8. một ga khác (Stockerau).
- **Mở thẳng một ảnh mẫu:** dùng `?sample=N`, ví dụ `http://127.0.0.1:8502/?sample=5`.

## 12. Hạn chế

1. **Chỉ có hai ga RailEye3D có ảnh**, mỗi ga một camera. Kết luận end-to-end chỉ đại diện cho hai cảnh cụ thể.
2. **Fels không phải tập test hoàn toàn mù.** Nó đã được xem khi phân tích lỗi để thiết kế R/F/P/H, và tỉ số L→E / chiều cao cũng đã được xem trên Fels trước khi chọn κ (κ vẫn lấy từ val). Ở protocol v2 không tham số nào được chọn trên Fels, nhưng phần thiết kế vẫn chịu ảnh hưởng. Con số 0.788 của v1 là "dev-test".
3. **Stockerau nhỏ và dễ** (41 người vi phạm, mép sân ga hiếm khi bị che). Nó không phân biệt được D/R/F/P/H hay hai bộ ngưỡng M2, nên nhiều lựa chọn được quyết định bởi quy tắc hoà (mục 9, 10.3).
4. **danger_zone khác miền với RailEye3D** (ga ngầm, camera cầm tay); L/E của nó là nhãn suy ra từ polygon, và quy ước L khác (`L_track`). Ngoài ra, một số ảnh Moscow (Kievskaya, Arbatskaya và bộ "holdout" chưa rõ ga) đã được dùng khi viết M2, nên kết quả của ngưỡng chỉnh tay trên Moscow (mục 10.8) có thể lạc quan.
5. **Cấu trúc các luật của M2 do người viết M2 thiết kế** trên vài ảnh. Protocol v2 chỉ chọn lại *tham số số*, không chọn lại được *thiết kế*.
6. **Ground truth L/E do một người gán**, và người này đã xem ảnh lỗi cùng vạch tự dò từ trước nên không hoàn toàn "mù". Chưa đo sai số giữa hai lần gán (`railguard line-agreement`).
7. **Quy ước của nhãn `beyond_safety_line` chưa xác định được.** 48 người đứng sát vạch tạo ra trần 0.934. Chọn dung sai trên test sẽ là rò rỉ dữ liệu, nên mục này chưa được xử lý.
8. **F dựa vào phía đường ray đã biết** (từ cách lắp camera). **H giả định người đứng thẳng:** người cúi hoặc ngồi có box thấp, nên E ước lượng gần L hơn thực tế.
9. **Thời gian đo trên CPU**, có nhiều tiến trình song song, chỉ để tham khảo. Prototype học thuật, không dùng cho hệ thống an toàn thực tế.

## 13. Kết luận và hướng phát triển

**Kết luận.**
- **Ground truth cho L/E cho phép tách lỗi theo module.** Detector, chứ không phải bộ dò vạch, là nút thắt lớn nhất: người bị bỏ sót là người bị che ≥ 50%, và detector COCO lớn hơn cũng không bắt được họ.
- **Bốn thành phần chỉ dùng một ảnh** (lọc bóng phản chiếu R, phán quyết khi chỉ có L F, che người P, ước lượng E theo chiều cao H), cùng YOLO11m, tăng F1 trên Fels **+0.14 đến +0.16** so với cấu hình gốc, với cả hai bộ ngưỡng M2. Precision theo người đạt 0.96–0.97; theo frame, hệ thống không có báo động sai nào.
- **Kết quả test chính thức (protocol v2): F1 0.752 trên Fels.** Kết quả này thấp hơn bản chỉnh tay (0.788) vì ngưỡng M2 chọn trên ga ngầm Moscow không hợp với ga ngoài trời đông người.
- **Domain shift là bài học lớn nhất của protocol v2:**
  - model học được tốt hơn hẳn trong cùng miền nhưng thất bại hoàn toàn khi chuyển miền;
  - M2 cổ điển dựa trên màu sơn vẫn hoạt động, nhưng ngưỡng của nó phải được chọn trên dữ liệu cùng miền;
  - một val cùng miền và đủ khó (Fels) đã chọn đúng ngưỡng chỉnh tay; một val dễ (Stockerau) thì không phân biệt được.

**Hướng phát triển** (xếp theo mức tác động ước tính):
1. **Thêm ga RailEye3D.** Annotation đã có cho 4 ga chưa dùng (Hausleiten, Absdorf-Hippersdorf, Kirchberg am Wagram, Etsdorf-Straß: 1558 frame, 7043 người). Cần xin ảnh từ tác giả. Có ảnh thì vừa có val cùng miền đủ khó, vừa có **test mù thật sự**.
2. **Người bị che khuất** (khoảng 63–66 FN): fine-tune detector trên các ga RailEye3D khác, hoặc phát hiện phần nhìn thấy được (đầu, vai) rồi suy ra vị trí chân.
3. **Làm R bền hơn với E sai:** chỉ áp R khi E có đủ bằng chứng, hoặc kết hợp với H. Đây là nguồn lỗi tăng mạnh nhất ở v2 (10 → 25 FN).
4. **M2 học được cùng miền:** fine-tune YOLO-seg trên ảnh RailEye3D có nhãn vùng (cần thêm ga có nhãn).
5. **Gộp thông tin theo thời gian:** giữ vạch của frame trước khi frame hiện tại bỏ cuộc.
6. **Xác định quy ước nhãn** (dung sai quanh L) trên một val có đủ người đứng sát vạch.
7. **Điểm chân bằng mắt cá (YOLO11m-Pose, thiếu thì dùng box):** +0.025 F1 trên Fels (mục 10.7); cần một val khó hơn Stockerau để chọn một cách hợp lệ.

## 14. Tái lập

```powershell
# Gán và kiểm tra L/E (đã làm; nhãn nằm trong labels/lines/)
.\.venv\Scripts\python.exe -m railguard label-lines

# --- Giai đoạn phát triển (protocol v1, mục 5–9)
.\.venv\Scripts\python.exe -m railguard eval-lines --method all --jobs 4 --render 5 --out outputs/real_eval/line_eval
.\.venv\Scripts\python.exe -m railguard eval-factorial --boundary-method hsv_canny_hough --out outputs/real_eval/factorial_test_hsv_canny_hough
.\.venv\Scripts\python.exe -m railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3
.\.venv\Scripts\python.exe -m railguard ablation --detectors yolo11m.pt --kappa 0.45 --out outputs/real_eval/kappa_sensitivity/k0.45

# --- Protocol v2 (mục 10); cần data/danger_zone/ (giải nén từ danger_zone.zip, xem PROTOCOL_V2.md)
.\.venv\Scripts\python.exe -m railguard m2-select --jobs 12            # G1, khoảng 1.5–2 giờ trên CPU
.\.venv\Scripts\python.exe -m railguard seg-m2 export                  # G1b: dữ liệu YOLO-seg
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0    # G1b: train trên GPU, khoảng 17 phút
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0
.\.venv\Scripts\python.exe -m railguard g2 --jobs 12                   # G2: chọn M2 cho pipeline, ablation trên Stockerau
.\.venv\Scripts\python.exe -m railguard g3 --jobs 12                   # G3: chấm Fels một lần
.\.venv\Scripts\python.exe -m railguard g4 --jobs 12                   # G4: phân tích lỗi
.\.venv\Scripts\python.exe -m railguard g5-swap --jobs 12              # G5: đổi chiều
.\.venv\Scripts\python.exe -m railguard.footpoint_eval                 # mục 10.7: tâm đáy box hay mắt cá
.\.venv\Scripts\python.exe -m railguard.station_compare                # mục 10.8: cổ điển hay học được, theo từng ga
.\.venv\Scripts\python.exe -m railguard demo --check                   # demo khớp G3
```

| Thư mục (`outputs/real_eval/`) | Nội dung |
|---|---|
| `labels_frozen.sha256`, `*.json` | Mã băm và bản sao nhãn L/E tại thời điểm đánh giá |
| `DECISIONS.txt` | Các quy tắc chọn và quyết định, ghi kèm thời điểm, theo đúng thứ tự đã thực hiện |
| `line_eval/`, `factorial*/`, `ablation*/`, `kappa_sensitivity/` | Giai đoạn phát triển (mục 5–9) |
| `m2_select/` | G1: điểm từng ảnh và từng tổ hợp (`train_frames.csv`, `val_frames.csv`), `summary.md`, `selection.json` |
| `seg_m2/` | G1b: lượt train YOLO-seg (`train/weights/best.pt`), `eval.json` |
| `g2/`, `g3/`, `g4/`, `g5_swap/` | G2–G5: lựa chọn, ablation, kết quả test, phân tích lỗi (`renders/`), đổi chiều |
| `footpoint_v2/` | Mục 10.7: so sánh điểm chân trên pipeline cuối (`footpoint.csv`, `footpoint.json`) |
| `station_compare/` | Mục 10.8: so sánh ba bộ dò vạch theo từng ga |

Thư mục `outputs/` và `data/` không được commit (`.gitignore`). Chạy lại các lệnh trên với cùng nhãn và cùng trọng số sẽ cho lại các con số này. Riêng train YOLO-seg trên GPU có thể khác một chút giữa các máy.
