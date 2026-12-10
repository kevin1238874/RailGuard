# Checklist Chỉnh Sửa & Chạy Lại Đồ Án CS406 (RailGuard — nhánh `protocol-v2`)

> **Bối cảnh:** Góp ý gốc rà soát commit `f58b7a2` (nhánh `protocol-v2`) với 8 trang **Yêu cầu đồ án CS406 – Xử lý ảnh và Ứng dụng** (kiểm tra song song bằng AGY `Gemini 4 Carbon (High)` và Codex `gpt-6.2-astra` `high`).
>
> **Kiểm chứng lại ngày 10/12/2026 trên máy có dữ liệu thật** (`data/`, `outputs/real_eval/`): từng mục được đối chiếu với code, file kết quả và nhật ký `DECISIONS.txt`. Phần lớn góp ý đúng và **đã được sửa trong repo (chưa commit)**. Chỗ nào góp ý gốc chưa chính xác được đánh dấu **⚠️ Điều chỉnh**. Rà soát phát hiện thêm 1 lỗi số liệu (mục P0.5).
>
> Ký hiệu: `[x]` đã sửa · `[ ]` còn phải làm tay.

## Tóm tắt

| Mục | Kết luận kiểm chứng | Trạng thái |
|---|---|---|
| P0.1. Crash `g2`/`g3`, CI của baseline | Đúng. CI đúng là **+0.094 đến +0.204** | [x] Sửa code, chạy lại G3, sửa tài liệu |
| P0.2. Bảng đổi chiều G5 | Đúng vấn đề, nhưng **không theo Cách 1** | [x] Sửa theo Cách 2 |
| P0.3. Ba hình RailEye3D | ⚠️ Hình **đã có sẵn** trên máy này, chỉ vắng trên GitHub (có chủ đích) | [ ] Xuất PDF từ máy này |
| P0.4. Lệnh `ablation` | Đúng | [x] |
| P0.5. (Mới) Dòng "không có F" ở mục 6.1 | Là số của cấu hình khác | [x] |
| P1.1. Cite `[15]` | Đúng | [x] |
| P1.2. Hình 8 | Đúng | [ ] Chụp giao diện demo |
| P1.3. `random erasing` | Đúng | [x] |
| P1.4. `DECISIONS.txt` | Đúng | [x] Xem lưu ý trước khi commit |
| P1.5. Khai báo thư viện | Đúng | [x] |
| P1.6. Keyframe Fels | Đúng; **không sửa JSON** | [x] |
| P2 | Đúng, trừ đề xuất ảnh mẫu Moscow cho demo | [x] 4/5 việc |

---

## Phần A — Lỗi nghiêm trọng (`P0`)

### [x] P0.1. Crash `FileNotFoundError` ở `g2.py` / `g3.py` và CI 95% của baseline YOLO11m

**Kiểm chứng:**
1. **Crash: đúng ở hai chỗ.** `g2.py` chép `ablation_v3/cache/det_yolo11m.pkl` mà không kiểm tra; `g3.py` đọc `predictions.csv` của `ablation_v3`. ⚠️ Điều chỉnh: `g2.py` L99–101 và `g3.py` L59–61 **không** crash, vì `Path.glob()` trên thư mục không tồn tại trả về rỗng (đã thử).
2. **CI: đúng.** `g3.json` chỉ có phép so với `yolo11n+auto` (+0.157, CI +0.100 đến +0.211). Tính lại bằng cùng hàm bootstrap (khối 10 frame, 2000 lần, seed 0) so với `yolo11m+auto`: **+0.151, CI +0.094 đến +0.204**.

**Đã sửa:**
- `railguard/g2.py`: chỉ chép cache khi file tồn tại; nếu không, `run_ablation` tự chạy YOLO và ghi cache.
- `railguard/g3.py`:
  - Giữ nguyên `vs_base_same_M2` (so với `yolo11n+auto`, phép so đã khai báo trước trong `DECISIONS.txt`).
  - Thêm `vs_base_same_detector_M2`: so với baseline **cùng detector với cấu hình cuối**. ⚠️ Điều chỉnh: không hard-code `yolo11m+auto` như góp ý gốc, vì ở chiều đổi (G5) detector được chọn là YOLO11n; code tự lấy detector từ tên cấu hình cuối.
  - Chỉ so với `ablation_v3` khi file tồn tại; nếu thiếu thì in cảnh báo kèm lệnh cần chạy, rồi bỏ qua.
  - Thêm ô baseline vào `cells_test_f1`.
- Đã chạy lại `railguard g3` (log: `outputs/real_eval/g3_rerun.log`): lựa chọn trên val vẫn trùng G2; `ablation.csv`, `selection.json` và 438/438 file kết quả trùng từng byte; mọi giá trị cũ trong `g3.json` giữ nguyên, chỉ thêm khoá mới (+0.151, CI +0.0939 đến +0.204) và ô `yolo11m+auto` (0.6006). Đã ghi vào `DECISIONS.txt` (mục 10/12/2026).
- Đã cập nhật CI ở `BAO_CAO.md` (Tóm tắt, bảng so sánh mục 6.1, bảng mục 6.5), `README.md`, `GIAI_THICH.md`; thêm dòng tương ứng vào bảng so sánh của `RESULTS.md` và `PROTOCOL_V2.md`.

---

### [x] P0.2. Đồng bộ kết quả đổi chiều (G5) giữa code và `BAO_CAO.md`

**Kiểm chứng: đúng.** `outputs/real_eval/g5_swap/g3/g3.json` cho `yolo11n+auto+R+F+P+H`, F1 test 0.949, Δ −0.013 (CI −0.039 đến 0.000). Bản báo cáo **trước** `f58b7a2` ghi đúng như vậy; lần viết lại `f58b7a2` mới đổi thành "detector cố định YOLO11m, 0.963 / 0.000". Hai số này đọc thẳng từ dòng `yolo11m+auto+R+F+P+H` trong bảng ablation, **không phải cấu hình mà quy tắc chọn ra**.

**⚠️ Không làm Cách 1** (sửa `g5.py` để cố định YOLO11m rồi chạy lại cho ra 0.963):
- Quy tắc G5 đã được **khai báo trước** trong `DECISIONS.txt` (30/11, 17:56: *"Same rules as G1 (val stage), G2 (amended) and G3"*), gồm cả bước chọn cỡ detector. Đổi quy tắc sau khi đã thấy kết quả để ra số đẹp hơn chính là kiểu "chọn theo test" mà cả protocol được dựng lên để tránh.
- Mục 16 của yêu cầu đồ án coi kết quả không tái lập là lỗi nghiêm trọng. Cách 2 làm báo cáo khớp đúng output mà code hiện có tạo ra.
- `RESULTS.md`, `PROTOCOL_V2.md`, `GIAI_THICH.md` vốn đã ghi đúng; chỉ `BAO_CAO.md` sai.

**Đã sửa (Cách 2):**
- Mục 6.5: YOLO11n, F1 0.949, Δ −0.013 (CI −0.039 đến 0.000); thêm dòng "Cỡ detector được chọn"; thêm nhận xét cỡ detector không ổn định giữa hai chiều; giải thích một người bị mất (bước P khi đi cùng YOLO11n; với YOLO11m, cấu hình đầy đủ và baseline cùng đạt 0.963, chỉ để tham khảo).
- Mục 3.5, 4.3, 5.2: thêm lại bước **chọn trong 5 cỡ YOLO11 trên val** (F1 với vạch gán tay, hoà thì lấy cỡ nhỏ hơn). Lần viết lại `f58b7a2` đã bỏ bước này, nên chữ "YOLO11n" ở mục 6.5 sẽ không có ngữ cảnh nếu không thêm lại.

---

### [ ] P0.3. Ba hình RailEye3D trong `docs/BAO_CAO.md`

**⚠️ Điều chỉnh:** cả ba file `stations.jpg`, `pipeline_steps.jpg`, `failure_cases.jpg` **đã có sẵn** trong `docs/figures/raileye3d/` trên máy này (sinh ngày 8/12). Chúng chỉ vắng trên GitHub vì `.gitignore` dòng 27, đúng ý đồ tuân thủ giấy phép RailEye3D. Không cần sinh lại.

**Đã sửa:** thêm ghi chú giấy phép ở mục 3.1 của báo cáo và cuối mục Testing của README.

**Còn lại:**
- [ ] Xuất bản PDF nộp bài **từ máy này** và kiểm tra đủ hình (Hình 1–7, cộng Hình 8 sau khi làm P1.2).

---

### [x] P0.4. Thứ tự lệnh tái lập trong `README.md` và Phụ lục D

**Kiểm chứng: đúng.** CLI `ablation` mặc định chỉ chạy n/s/m; lệnh cũ chỉ chạy `yolo11m.pt` nên thiếu `yolo11n+auto` mà G3 cần, và lệnh nằm sau G2/G3.

**Đã sửa:** README và Phụ lục D dùng lệnh với đủ 5 detector, đặt **trước** G2/G3, kèm chú thích lý do (G2/G3 dùng lại cache YOLO trên CPU; G3 so với cấu hình CĐ-tay ở phụ lục A.1):
```powershell
railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3
```

---

### [x] P0.5. (Mới) Dòng "↳ cùng đối chứng, không có F" ở bảng mục 6.1

Báo cáo ghi `0.333 / 0.003 / 0.005, TP/FP/FN 1 / 2 / 384`. Đó là số của `yolo11m+auto`, tức tắt **cả** P/F/R/H. Cùng đối chứng, chỉ bỏ F (H không chạy khi không có F) là `yolo11m+auto+R+P` = `1.000 / 0.003 / 0.005, 1 / 0 / 384` (`outputs/real_eval/g5_swap/g2/cand_c/ablation.csv`). Đã sửa; F1 0.005 và kết luận không đổi.

Các số khác của báo cáo đã được đối chiếu lại với file kết quả: bảng 6.1 (cả "Đối chứng − Đề xuất" +0.012, CI −0.023 đến +0.044), confusion matrix, bảng 6.3, bảng 2×2 ở 6.4, phụ lục A.1. Tất cả khớp.

---

## Phần B — Nên sửa trước khi nộp (`P1`)

### [x] P1.1. Trích dẫn `[15]` trong thân báo cáo
Đã đổi thành `OpenCV [15] hiện thực bản xác suất [5]` ở mục 2.2. Đã kiểm tra bằng script: cả 19/19 tài liệu đều được cite (yêu cầu ở Mục 13).

### [ ] P1.2. Chụp Hình 8 (giao diện demo) và xoá comment `TODO`
**⚠️ Điều chỉnh:** nên dùng một **ảnh mẫu Fels** (ví dụ mẫu "R loại bóng" hoặc "đông người dùng F + H") thay vì ảnh Moscow. Pipeline được thiết kế cho camera gắn trên thân tàu; trên ga ngầm Moscow bộ dò cổ điển gần như không dò được vạch (0/58 ảnh test), nên ảnh chụp sẽ chỉ thấy kết quả hỏng. Ảnh có khung RailEye3D thì lưu vào `docs/figures/raileye3d/` (đã nằm trong `.gitignore`, giống Hình 1, 3, 7).

Các bước:
1. `.\.venv\Scripts\python.exe -m railguard demo`, mở http://127.0.0.1:8502/.
2. Chọn mẫu, bấm **Phân tích**, chụp cả kết luận, ảnh kết quả cạnh baseline và các bước trung gian.
3. Lưu thành `docs/figures/raileye3d/demo_ui.png`.
4. Thay dòng `<!-- TODO: chèn Hình 8 ... -->` ở mục 8 của báo cáo bằng:
   ```markdown
   ![Hình 8](figures/raileye3d/demo_ui.png)

   *Hình 8. Giao diện demo trên một frame Fels: kết luận của frame, ảnh kết quả đặt cạnh baseline, các bước trung gian và kết luận từng người.*
   ```

### [x] P1.3. Augmentation của YOLO11n-seg
Đã xoá `random erasing 0.4` ở mục 5.3. Kiểm chứng trên bản ultralytics 8.4.215 đã cài: `erasing` chỉ được dùng trong `ClassificationDataset`. Các tham số còn lại khớp `outputs/real_eval/seg_m2/train/args.yaml` và log train (AdamW, lr 0.002, momentum 0.9 là do `optimizer=auto` tự chọn).

### [x] P1.4. Commit bằng chứng `DECISIONS.txt` và `labels_frozen.sha256`
- Đã chép `outputs/real_eval/DECISIONS.txt` → `docs/DECISIONS.txt` và `outputs/real_eval/labels_frozen.sha256` → `docs/labels_frozen.sha256` (mã băm vẫn khớp hai file nhãn hiện tại).
- Đã cập nhật đường dẫn trong `BAO_CAO.md` (mục 3.2, 5.1, Phụ lục D), `README.md`, `GIAI_THICH.md`, `PROTOCOL_V2.md`.
- **Lưu ý trước khi commit:**
  - Nhật ký có vài câu như *"per user"*, *"agreed with the user"*, *"requested by the user"*. Đọc lại toàn bộ trước khi công khai. Không nên sửa nội dung hay thời gian trong nhật ký (sẽ mất giá trị bằng chứng); nếu không muốn công khai thì bỏ file khỏi commit.
  - `docs/DECISIONS.txt` là bản sao. Khi thêm mục mới vào `outputs/real_eval/DECISIONS.txt`, nhớ chép lại.

### [x] P1.5. Khai báo thư viện
- `pyproject.toml`: thêm `matplotlib>=3.7,<4` vào `dependencies` (bản đang dùng: 3.11.2).
- `requirements.txt`: đổi thành `-e .[vision]`, nên `pip install -r requirements.txt` đủ để chạy demo và vẽ hình; `requirements-full.txt` có thêm pytest.
- README: bỏ dòng `pip install matplotlib` riêng.

### [x] P1.6. Mô tả keyframe và trường `annotator`
- **Kiểm chứng: đúng.** Stockerau 3 keyframe (0, 15, 90) + 34 frame duyệt; Fels 1 keyframe (15) + 272 frame duyệt; `annotator` để trống.
- Đã sửa mục 3.2 của báo cáo: *"Stockerau 3 keyframe; Fels 1 keyframe vì khung nhìn đủ ổn định"*.
- **Không sửa hai file JSON:** SHA-256 hiện vẫn khớp `labels_frozen.sha256` (đã kiểm tra). Thêm tên người gán sẽ đổi mã băm và mất bằng chứng chốt nhãn. Nếu cần ghi tên người gán, ghi trong `labels/lines/README.md`.

---

## Phần C — Tối ưu thêm và đồng bộ ôn bảo vệ (`P2`)

- [x] **Đồng bộ `GIAI_THICH.md` với báo cáo:**
  - Mục 5.1: baseline YOLO11m + CĐ-chọn (0.601, +0.151, CI mới), thêm dòng đối chứng; các "gốc" YOLO11n (+0.157, +0.103) chuyển thành ghi chú.
  - Mục 5.5: đánh dấu hàng baseline; "+0.135 (v1), +0.151 (v2)".
  - Mục 12: câu trả lời "kết quả chính", thêm câu hỏi *"Sao DECISIONS.txt ghi +0.157 còn báo cáo ghi +0.151?"*.
  - ⚠️ Điều chỉnh: L306–307 (G5, YOLO11n, 0.949) **vốn đã đúng**, chỉ thêm Δ −0.013.
  - Thêm (góp ý gốc chưa nêu): mục 5.4 (bảng 2×2) và bảng 3.4 (hiệu quả từng luật) đang dùng số YOLO11n/v1, nay đổi sang số như báo cáo (0.16–0.20 / 0.08–0.12; FP 67 → 8, frame không có vạch 40 → 8, FP 44 → 7).
- [x] **19 ca UNKNOWN ở mục 6.1:** đã sửa thành *"19 bị phán UNKNOWN (18 ở frame không có vạch, 1 có chân nằm ngoài ảnh)"*, khớp `confusion.json` và bảng 7.1.
- [x] **`configs/README.md`:** bỏ hướng dẫn `streamlit run app.py` (`app.py` không còn), thay bằng `railguard calibrate --image ... --out configs/<sequence>.yaml`, và ghi rõ pipeline cuối không dùng file hiệu chỉnh. ⚠️ Không đưa `railguard demo` vào vì demo không có chức năng hiệu chỉnh.
- [x] **Docstring `railguard/footpoint_eval.py`:** đổi thành `python -m railguard.footpoint_eval`.
- [ ] **(Tuỳ chọn, không khuyến nghị) ảnh mẫu CC BY 4.0 cho demo:** bộ dò cổ điển gần như không dò được vạch trên ảnh Moscow, nên mẫu dự phòng sẽ cho kết quả hỏng và dễ gây hiểu lầm. README đã ghi rõ ảnh mẫu cần dữ liệu RailEye3D, và giảng viên vẫn tải ảnh lên được. Nếu vẫn thêm thì phải ghi nguồn (CC BY 4.0) trong README.
- **Hai câu hỏi kỹ thuật sâu khi bảo vệ** (đã kiểm chứng trong code):
  1. Bước **F** (`estimate_safety_line` trong `railguard/single_image.py`) **luôn dùng mặt nạ màu HSV**, kể cả khi bộ dò chính là `lab_hough_ransac` (LAB).
  2. Chỉ `*_ransac` và `hybrid_region_evidence` chạy RANSAC; `*_canny_hough` khớp trực tiếp từng đoạn Hough; `*_cluster` gom đoạn bằng Union-Find rồi khớp bằng SVD có trọng số (`railguard/line_models.py`).

---

## Phần D — Chạy lại

### Trên máy này (đã có `data/` và `outputs/`)

Không cần chạy lại toàn bộ: các kết quả đã có khớp báo cáo. Ngày 10/12 đã chạy lại:
- `railguard g3`: để `g3.json` có khoá CI mới; mọi số cũ trùng khớp.
- `pytest -q`: 199 passed.
- `railguard demo --check`: 310/310 frame khớp (log: `outputs/real_eval/demo_check_v3.log`; lần kiểm tra trước là 30/11, trước khi `f58b7a2` sửa `demo_app.py` và `final_pipeline.py`).

Còn lại: chụp Hình 8 (P1.2), xuất PDF (P0.3), xem lại diff và commit.

### Trên máy sạch (tái lập đầy đủ)

⚠️ Điều chỉnh so với góp ý gốc: train YOLO11n-seg là **bắt buộc** trước G2, không phải tuỳ chọn. G2 đọc `outputs/real_eval/seg_m2/train/weights/best.pt`, file này không có trong repo.

```powershell
# 0. Môi trường và unit test
.\.venv\Scripts\python.exe -m pip install -r requirements-full.txt
.\.venv\Scripts\python.exe -m pytest -q

# 1. Manifest, chia theo ga, tập đổi chiều
.\.venv\Scripts\python.exe -m railguard prepare --annotations data/annotations/raileye3d_dataset --images data --out data/processed/manifest.csv
.\.venv\Scripts\python.exe -m railguard audit   --manifest data/processed/manifest.csv --out outputs/data_audit.json
.\.venv\Scripts\python.exe -m railguard split   --manifest data/processed/manifest.csv --out data/processed/splits.csv
.\.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('data/processed/splits.csv',dtype=str,keep_default_na=False); d['split']=d['split'].map({'val':'test','test':'val'}).fillna(d['split']); d.to_csv('data/processed/splits_swap.csv',index=False)"

# 2. G1: chọn ngưỡng bộ dò vạch trên danger_zone (CPU, khoảng 1.5–2 giờ)
.\.venv\Scripts\python.exe -m railguard m2-select --jobs 12

# 3. G1b: bộ dò học được, BẮT BUỘC trước G2 (GPU, khoảng 17 phút)
.\.venv\Scripts\python.exe -m railguard seg-m2 export
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0

# 4. Mốc CĐ-tay (protocol v1), đủ 5 cỡ detector: cache YOLO trên CPU và mốc so sánh cho G3
.\.venv\Scripts\python.exe -m railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3

# 5. G2 → G3 → G4 → G5
.\.venv\Scripts\python.exe -m railguard g2 --jobs 12
.\.venv\Scripts\python.exe -m railguard g3 --jobs 12
.\.venv\Scripts\python.exe -m railguard g4 --jobs 12
.\.venv\Scripts\python.exe -m railguard g5-swap --jobs 12

# 6. Phân tích bổ sung (sau G5, vì station_compare dùng lại số của G2/G3/G5)
.\.venv\Scripts\python.exe -m railguard.confusion
.\.venv\Scripts\python.exe -m railguard.station_compare
.\.venv\Scripts\python.exe -m railguard.detector_eval
.\.venv\Scripts\python.exe -m railguard.preprocess_eval
.\.venv\Scripts\python.exe -m railguard.footpoint_eval

# 7. Phụ lục A (giai đoạn phát triển)
.\.venv\Scripts\python.exe -m railguard eval-lines --method all --jobs 4 --out outputs/real_eval/line_eval
.\.venv\Scripts\python.exe -m railguard eval-factorial --boundary-method hsv_canny_hough --out outputs/real_eval/factorial_test_hsv_canny_hough

# 8. Hình báo cáo và kiểm tra demo
.\.venv\Scripts\python.exe scripts/make_report_figures.py
.\.venv\Scripts\python.exe -m railguard demo --check
```

### Checklist chốt trước khi xuất PDF và `git push`
- [x] `pytest -q` pass 100% (199 passed).
- [x] `railguard demo --check` báo `310/310 frames identical` với code hiện tại.
- [ ] Đủ 8 hình trong bản PDF, không còn `TODO` (còn Hình 8).
- [x] 19/19 tài liệu tham khảo `[1]–[19]` đều được cite trong thân báo cáo.
- [x] CI của +0.151 và bảng đổi chiều G5 khớp giữa `g3.json`, `g5_swap/g3/g3.json`, `BAO_CAO.md`, `README.md`, `GIAI_THICH.md`, `RESULTS.md`, `PROTOCOL_V2.md`.
- [x] `docs/DECISIONS.txt` và `docs/labels_frozen.sha256` đã có trong repo (chưa commit).
- [ ] Xem lại `git diff` và commit (chưa commit gì).
