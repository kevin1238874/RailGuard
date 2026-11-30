# RailGuard: giải thích toàn bộ đồ án

> Tài liệu này giải thích **đồ án đang có gì, vì sao làm như vậy, và cách đọc các con số**, theo thứ tự từ bài toán tới kết quả. Số liệu đầy đủ: [BAO_CAO.md](BAO_CAO.md) (báo cáo gộp), [RESULTS.md](RESULTS.md) (chi tiết), [PROTOCOL_V2.md](PROTOCOL_V2.md) (quy tắc v2). Nhật ký quyết định: `outputs/real_eval/DECISIONS.txt`.

---

## 1. Bài toán trong một câu

Từ **một ảnh** chụp bởi camera gắn trên thân tàu đang đỗ ở sân ga, cho biết **hành khách nào đang đứng vượt vạch an toàn**.

- **Đầu vào:** một ảnh RGB 1088×1920, cộng thông tin "đường ray nằm ở phía nào của ảnh" (biết từ cách lắp camera).
- **Đầu ra:** mỗi người được gán **SAFE** (an toàn), **DANGER** (vượt vạch) hoặc **UNKNOWN** (không đủ thông tin để phán). Mỗi frame: có cần cảnh báo hay không.
- **Nguyên tắc an toàn:** khi không chắc thì trả UNKNOWN, **không bao giờ mặc định SAFE**.

**Vì sao chỉ dùng một ảnh?** Camera đi theo tàu, nên mỗi lần dừng là một ga mới, một góc nhìn mới. Không có thời gian hiệu chỉnh trước, cũng không thể dựa vào các frame cũ. Vì vậy vạch phải được dò lại tự động trên từng ảnh.

---

## 2. Ba đường cần biết trên sân ga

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

## 3. Pipeline: hệ thống làm gì với một ảnh

```
Ảnh ─► M3: YOLO11m tìm người (box)
  │              │
  │              ▼ (P) xoá các cạnh nằm trong box người
  └────► M2: dò vạch: mặt nạ màu → Canny → Hough/RANSAC → chọn cặp (L, E)
                 │
                 ├─ tìm được L và E ─► (R) bỏ box có chân bên kia E quá 0.5 × bề rộng box
                 └─ không tìm được ─► (F) chỉ dò L, coi biên ảnh là E
                                        └─► (H) ước lượng E ≈ L + 0.507 × chiều cao người, rồi áp R
                                                   │
                                                   ▼
                          M4: chân vượt L → DANGER; còn lại SAFE; không có vạch → UNKNOWN
```

### 3.1. Các module chính

| Module | Làm gì | Kỹ thuật | Code |
|---|---|---|---|
| **M2: dò vạch** | Tìm L và E trong ảnh | Xử lý ảnh cổ điển: mặt nạ màu HSV/LAB để tách sơn vàng/trắng → Canny lấy cạnh → Hough (hoặc RANSAC) tìm đoạn thẳng → chọn cặp đường hội tụ cùng điểm tụ và có bằng chứng hai phía | [boundaries.py](../railguard/boundaries.py) |
| **M3: phát hiện người** | Tìm box từng người, lấy **điểm chân** = tâm cạnh đáy box | YOLO11m pretrained COCO, **không train lại**; `conf` 0.50, ảnh 1280 | [detection.py](../railguard/detection.py) |
| **M4: phán quyết** | So điểm chân với L, E | Hình học: dấu của khoảng cách điểm–đường thẳng | [geometry.py](../railguard/geometry.py), [pipeline.py](../railguard/pipeline.py) |

### 3.2. Bốn luật hình học tự thiết kế (R, F, P, H)

Mỗi luật sinh ra để sửa **một loại lỗi đã đo được** trong lúc phân tích:

| Luật | Lỗi gặp phải | Cách sửa | Hiệu quả (Fels) |
|---|---|---|---|
| **R** (Reflection: lọc phản chiếu) | Thân tàu bằng thép phản chiếu hành khách; YOLO phát hiện cả bóng → báo động sai | Bỏ box có chân nằm bên kia E quá 0.5 × bề rộng box | Báo động sai 80 → 9 (với vạch gán tay), recall không đổi |
| **F** (Fallback: chỉ có L) | Ga đông, khách đứng sát cửa che mất E → M2 bỏ cuộc → cả frame UNKNOWN | Dò riêng L (đường có sơn phía đường ray, không có sơn phía sân ga), coi biên ảnh là E | Frame không có vạch 23 → 7 |
| **P** (Person mask: che người) | Viền người bị nhầm thành vạch | Xoá các điểm cạnh nằm trong box người trước Hough | Chỉ có lợi khi đi cùng F |
| **H** (Height: E theo chiều cao) | Khi dùng F thì không có E thật, nên R không chạy được → bóng phản chiếu lọt lại | Do phối cảnh, khoảng L→E tỉ lệ với chiều cao người ở cùng độ sâu: E ≈ L + κ × chiều cao box, κ = 0.507 (đo trên val) | Loại 29/32 bóng còn lại, không mất người thật nào |

Code: [single_image.py](../railguard/single_image.py), cấu hình cuối gom lại ở [final_pipeline.py](../railguard/final_pipeline.py) (cả đánh giá lẫn demo dùng chung file này).

---

## 4. Dữ liệu

| Bộ dữ liệu | Là gì | Dùng để làm gì |
|---|---|---|
| **RailEye3D, ga Stockerau** | 37 frame, 252 người (41 vi phạm). Người đứng xa mép, mép ít bị che → **ga dễ** | **Val:** chọn mọi tham số và cấu hình |
| **RailEye3D, ga Fels** | 273 frame, 1039 người (385 vi phạm). Khách chen sát cửa tàu, che mép → **ga khó** | **Test:** báo cáo kết quả |
| **Nhãn L/E tự gán** | RailEye3D không có toạ độ vạch, nhóm tự vẽ L_safe, L_track, E cho từng frame bằng công cụ `railguard label-lines`; chốt bằng mã băm SHA-256 | Đo sai số M2 trực tiếp; tách lỗi theo module. **Không dùng để train** |
| **danger_zone** | 640 ảnh từ 14 ga tàu điện ngầm Moscow (Roboflow, CC BY 4.0), có nhãn vùng nguy hiểm; chia theo ga: 10 train / 2 val / 2 test | Chọn ngưỡng M2 bằng dữ liệu (v2); train YOLO11n-seg đối chứng |

**Nhãn để chấm điểm** là thuộc tính `beyond_safety_line` (người có vượt vạch không) có sẵn trong RailEye3D.

**Vì sao không có rò rỉ dữ liệu:** mọi tập đều chia **theo ga**, nên không có frame nào của cùng một video vừa ở val vừa ở test.

---

## 5. Hai giai đoạn thực nghiệm: v1 và v2

Đây là điểm quan trọng nhất để hiểu các con số.

### 5.1. Vấn đề ban đầu

Các ngưỡng của M2 (Canny, Hough...) được **chỉnh tay** bởi người viết M2, trên vài ảnh có sẵn. Câu hỏi đặt ra: kết quả có bị "lạc quan" vì các ngưỡng đó đã được chỉnh theo ảnh của chính các ga dùng để đánh giá không?

### 5.2. v1: giai đoạn phát triển

- Ngưỡng M2: **chỉnh tay**.
- Phân tích lỗi trên cả Stockerau và Fels để thiết kế R, F, P, H. Mọi lựa chọn cuối cùng dựa trên Stockerau.
- Kết quả Fels: **F1 0.788**, nhưng Fels đã được xem nhiều lần khi thiết kế, nên con số này là **"dev-test" (lạc quan)**.

### 5.3. v2: protocol kiểm chứng (giống train/val/test chuẩn)

| Bước | Làm gì | Dữ liệu |
|---|---|---|
| **G0** | Khai báo trước quy tắc chọn, ghi giờ vào DECISIONS.txt | — |
| **G1** | Dò lưới **63 tổ hợp** ngưỡng M2 (7 phương pháp × 3 hệ số Canny × 3 mức Hough); giữ top 5 trên train, chọn theo trung bình val | Train: danger_zone 10 ga. Val: danger_zone 2 ga + Stockerau |
| **G1b** | Train **YOLO11n-seg** tô vùng nguy hiểm (M2 học được, để đối chứng), trên GPU | danger_zone |
| **G2** | Chọn M2 cho pipeline trong 3 ứng viên (a: chọn ở G1, b: chỉnh tay, c: học được) theo **F1 phát hiện vi phạm**; ablation R/F/P/H | Stockerau |
| **G3** | **Khoá code bằng mã băm**, chấm Fels **đúng một lần** | Fels |
| **G4** | Phân tích lỗi (không sửa phương pháp nữa) | Fels |
| **G5** | Đổi chiều: val Fels, test Stockerau, để kiểm tra độ ổn định | Hai ga đổi vai |

Kết quả Fels: **F1 0.752**. Đây là **kết quả test chính thức**.

Code: [m2_select.py](../railguard/m2_select.py) (G1), [seg_m2.py](../railguard/seg_m2.py) (G1b), [g2.py](../railguard/g2.py)–[g5.py](../railguard/g5.py).

---

## 6. Cách tính điểm

- **F1 theo người (chỉ số chính):**
  - TP: người vi phạm bị phán DANGER.
  - FN: người vi phạm bị phán SAFE/UNKNOWN, **bị detector bỏ sót**, hoặc ở frame không có vạch. (Tính end-to-end: lỗi của mọi module đều bị phạt.)
  - FP: người an toàn hoặc box thừa (bóng phản chiếu) bị phán DANGER.
  - Không dùng accuracy vì dữ liệu mất cân bằng (16–37% người vi phạm).
- **F1 theo frame:** "frame này có cần cảnh báo không?" (frame UNKNOWN không tính).
- **`success@τ` của M2:** tỉ lệ frame mà cả L và E lệch không quá τ so với nhãn tự gán (v2: τ = 2.5% bề rộng ảnh).
- **Khoảng tin cậy 95% (CI):** bootstrap theo khối 10 frame liền nhau, 2000 lần. Nếu CI của một chênh lệch **không chứa 0** thì chênh lệch đó đáng tin.
- **Ghép box dự đoán với box nhãn:** IoU ≥ 0.5.

---

## 7. Kết quả chính và ý nghĩa

### 7.1. Con số chính trên Fels

| Cấu hình | Precision | Recall | F1 |
|---|---|---|---|
| Gốc: YOLO11n + M2 chỉnh tay | 0.842 | 0.527 | 0.649 |
| v1: YOLO11m + M2 chỉnh tay + R + F + P + H | 0.963 | 0.667 | 0.788 *(lạc quan)* |
| **v2: YOLO11m + M2 chọn trên danger_zone + R + F + P + H** | **0.971** | **0.613** | **0.752** *(chính thức)* |
| Trần: box người đúng + vạch gán tay | 1.000 | 0.875 | 0.934 |

- **v2 hơn gốc +0.103** (CI +0.045 đến +0.158).
- **Theo frame: precision 1.000**, nghĩa là không có frame nào bị báo động sai.
- **Precision cao, recall thấp hơn:** hệ thống ít khi báo nhầm, nhưng vẫn bỏ sót người (chủ yếu người bị che khuất).

### 7.2. Vì sao v2 thấp hơn v1 (−0.037)?

Hai cấu hình **giống hệt nhau**, chỉ khác ngưỡng M2, nên toàn bộ chênh lệch đến từ M2:
- Ngưỡng chọn trên Moscow (Canny cao hơn, Hough chặt hơn) đòi hỏi đoạn cạnh dài và rõ.
- Ở Moscow, ranh giới dài và ít bị che, nên ngưỡng cao lọc nhiễu tốt.
- Ở Fels, mép bị người che thành từng đoạn ngắn, nên ngưỡng cao làm mất bằng chứng: M2 bỏ cuộc nhiều hơn, hoặc đặt E lệch khiến **R loại nhầm người thật** (10 → 25 người).

Đây là **domain shift** (khác miền dữ liệu: ga ngầm, camera cầm tay → ga ngoài trời, camera trên tàu).

**Không được đổi lại ngưỡng v1 sau khi thấy kết quả test**, vì như vậy là chọn theo tập test.

### 7.3. Bảng 2×2: lỗi nằm ở module nào?

| | Vạch gán tay | Vạch tự dò |
|---|---|---|
| Box người đúng | 0.934 | 0.817 |
| YOLO11n | 0.743 | 0.649 |

- Thay box đúng bằng YOLO mất **0.17–0.19 F1**; thay vạch gán tay bằng vạch tự dò mất **0.05–0.12**.
- → **Detector là nút thắt lớn nhất.**
- Người bị bỏ sót là **người bị che ≥ 50%**. YOLO11l/x cũng không bắt được họ (cùng bỏ sót 65 người), chỉ bắt thêm bóng phản chiếu. Đây là kết quả âm nhưng có giá trị.
- **Trần 0.934:** ngay cả khi box và vạch đều đúng, 48 người đứng sát vạch vẫn bị phán SAFE, do quy ước của nhãn.

### 7.4. Đóng góp của từng luật (ablation v1, Fels)

| Cấu hình | F1 | FP |
|---|---|---|
| YOLO11m + M2 | 0.653 | 63 |
| + R | 0.705 | 8 |
| + R + F | 0.749 | 19 |
| + R + F + P | 0.755 | 39 |
| + R + F + P + H | 0.788 | 10 |

Quy luật giống nhau ở cả v1 và v2: **R tăng precision, F tăng recall, H dọn bóng phản chiếu mà F để lọt, P giúp khi đi cùng F.**

### 7.5. M2 học được (YOLO11n-seg)

- Trên ga test Moscow: `success@τ` **0.83**, tốt hơn hẳn M2 cổ điển (khoảng 0.35).
- Trên Stockerau: **0/37 frame**. Model không nhận ra vạch ở ga ngoài trời.
- → **Học trong một miền không chuyển được sang miền khác.** M2 cổ điển (dựa trên màu sơn) vẫn chạy được, chỉ cần chọn ngưỡng trên dữ liệu cùng miền.
- **So sánh theo từng ga** (BAO_CAO mục 7.7): bộ dò học được thắng ở cả 4 ga ngầm Moscow, bộ dò cổ điển thắng ở cả 2 ga ngoài trời. Câu trả lời cho "cách nào tốt hơn" là **tuỳ ga**: ga đó có giống dữ liệu dùng để train hoặc chọn tham số hay không.

### 7.6. Đổi chiều (G5)

- Khi lấy **Fels (khó) làm val**, quy trình **tự chọn ngưỡng chỉnh tay**, khớp với kết luận ở 7.2.
- Stockerau quá dễ để làm test (cấu hình gốc đã đạt 0.962).
- → Bài học: **val phải cùng miền và đủ khó** mới phân biệt được các lựa chọn.

### 7.7. Điểm chân: tâm đáy box hay mắt cá chân?

Chạy lại trên pipeline cuối v2, so 4 cách lấy điểm chân (YOLO11m-Pose cho mắt cá):

| Điểm chân | F1 val | F1 test |
|---|---|---|
| **Tâm đáy box (cấu hình cuối)** | 0.963 | 0.752 |
| Box từ pose, tâm đáy (đối chứng) | 0.963 | 0.763 |
| Mắt cá, thiếu thì dùng box | 0.963 | 0.777 |
| Mắt cá, thiếu thì UNKNOWN | 0.962 | 0.752 |

- Stockerau **hoà** nên theo quy tắc khai báo trước **giữ tâm đáy box**.
- Trên Fels, mắt cá + fallback hơn **+0.025** (CI +0.007 đến +0.046), nhưng vì là kết quả test nên chỉ ghi nhận làm **hướng phát triển**.
- Ở giai đoạn 1 (YOLO11n, chưa có R/F/P/H), hai cách ngang nhau. Khi bóng phản chiếu đã được lọc và vạch tốt hơn, sai số vị trí bàn chân mới trở nên đáng kể.

Code: [footpoint_eval.py](../railguard/footpoint_eval.py).

---

## 8. "Không train gì có ổn không?"

Ổn, và đây là lựa chọn có lý do:
- **YOLO11** dùng trọng số COCO có sẵn; lớp "person" của COCO đã đủ tốt, và không có dữ liệu cùng miền để fine-tune.
- **M2** là xử lý ảnh cổ điển, đúng trọng tâm môn Xử lý ảnh.
- **Vẫn có bước "học" theo nghĩa chọn tham số bằng dữ liệu:** G1 dò lưới 63 tổ hợp trên danger_zone, theo đúng quy trình train/val/test.
- **Có thử train thật** (YOLO11n-seg trên danger_zone), và kết quả cho thấy model học được thất bại khi chuyển miền. Đây chính là bằng chứng cho lựa chọn cổ điển.

---

## 9. Demo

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

## 10. Hạn chế (nên tự nói ra khi trình bày)

1. Chỉ có **hai ga** RailEye3D có ảnh, nên kết luận chỉ đại diện cho hai cảnh.
2. **Fels không hoàn toàn mù:** đã được xem khi thiết kế R/F/P/H (v2 không chọn tham số nào trên Fels, nhưng thiết kế vẫn chịu ảnh hưởng).
3. **Stockerau nhỏ và dễ**, nên nhiều lựa chọn được quyết định bằng quy tắc hoà.
4. danger_zone **khác miền** và nhãn vạch là suy ra từ polygon.
5. v2 chỉ chọn lại **tham số số**, cấu trúc các luật M2 vẫn do người thiết kế.
6. Nhãn vạch do **một người** gán.
7. **Trần 0.934** do quy ước nhãn với người đứng sát vạch.
8. Prototype học thuật, đo trên CPU, không dùng cho hệ thống an toàn thực tế.

---

## 11. Hướng phát triển

1. **Xin ảnh 4 ga RailEye3D chưa dùng** (đã có annotation, 1558 frame, 7043 người): vừa có val khó cùng miền, vừa có test mù thật.
2. **Người bị che khuất:** fine-tune detector, hoặc phát hiện đầu/vai rồi suy ra chân.
3. **Làm R bền hơn khi E sai:** chỉ áp R khi E có đủ bằng chứng.
4. **M2 học được cùng miền:** YOLO-seg train trên ảnh RailEye3D có nhãn vùng.
5. **Điểm chân bằng mắt cá** (+0.025 trên Fels), cần val khó hơn để chọn hợp lệ.

---

## 12. Bản đồ code và thư mục

| Đường dẫn | Nội dung |
|---|---|
| [railguard/boundaries.py](../railguard/boundaries.py) | M2: 7 phương pháp dò vạch, tham số Canny/Hough (`set_m2_params`) |
| [railguard/detection.py](../railguard/detection.py) | M3: YOLO bbox và pose |
| [railguard/geometry.py](../railguard/geometry.py), [pipeline.py](../railguard/pipeline.py) | M4: hình học và phán quyết |
| [railguard/single_image.py](../railguard/single_image.py) | F, R, H |
| [railguard/final_pipeline.py](../railguard/final_pipeline.py) | Cấu hình cuối (v2, v1, gốc), dùng chung cho đánh giá và demo |
| [railguard/line_labeler.py](../railguard/line_labeler.py), [line_labels.py](../railguard/line_labels.py), [line_eval.py](../railguard/line_eval.py) | Công cụ gán nhãn L/E và chấm M2 |
| [railguard/factor_eval.py](../railguard/factor_eval.py), [ablation.py](../railguard/ablation.py) | Bảng 2×2, ablation D/R/F/P/H, bootstrap |
| [railguard/danger_zone.py](../railguard/danger_zone.py), [m2_select.py](../railguard/m2_select.py), [seg_m2.py](../railguard/seg_m2.py) | v2: dữ liệu Moscow, G1, YOLO-seg |
| [railguard/g2.py](../railguard/g2.py) … [g5.py](../railguard/g5.py) | v2: G2–G5 |
| [railguard/footpoint_eval.py](../railguard/footpoint_eval.py) | So sánh điểm chân |
| [railguard/evaluate.py](../railguard/evaluate.py), [metrics.py](../railguard/metrics.py) | Chấm điểm theo người/frame |
| [railguard/demo_app.py](../railguard/demo_app.py) | Web demo |
| [railguard/cli.py](../railguard/cli.py) | Mọi lệnh `python -m railguard ...` |
| `tests/` | Unit test (`python -m pytest -q`) |
| `labels/lines/` | Nhãn L/E tự gán |
| `outputs/real_eval/` | Kết quả mọi lượt chạy và `DECISIONS.txt` (không commit) |
| `data/` | Ảnh RailEye3D và danger_zone (không commit; ảnh RailEye3D không được chia sẻ lại) |

---

## 13. Câu hỏi thường gặp khi bảo vệ

**Kết quả chính là bao nhiêu?** F1 0.752 trên Fels theo v2 (chấm một lần, code đã khoá), hơn cấu hình gốc +0.103, không có frame báo động sai.

**Sao báo cáo có cả 0.788?** Đó là v1, Fels đã được xem khi thiết kế nên lạc quan. Giữ lại để so sánh và để thấy chênh lệch chỉ đến từ ngưỡng M2.

**Có rò rỉ dữ liệu không?** Không theo nghĩa chọn tham số: chia theo ga, và v2 không chọn gì trên Fels. Có hạn chế đã nêu: Fels từng được xem khi thiết kế các luật.

**Sao không dùng model lớn hơn?** Đã thử YOLO11l/x: không bắt thêm người, chỉ bắt thêm bóng phản chiếu.

**Sao không dùng deep learning để dò vạch?** Đã thử YOLO11n-seg: tốt trong cùng miền (0.83) nhưng 0/37 frame ở ga ngoài trời.

**Lỗi lớn nhất còn lại là gì?** Detector bỏ sót người bị che (khoảng 63 người), rồi đến người đứng sát vạch (khoảng 42), rồi R loại nhầm khi E dò sai (25).

**Mắt cá có tốt hơn không?** Trên test thì có (+0.025), nhưng val hoà nên theo quy tắc vẫn giữ tâm đáy box; đây là hướng phát triển.
