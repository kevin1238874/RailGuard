# Checklist Chỉnh Sửa & Chạy Lại Đồ Án CS406 (RailGuard — nhánh `protocol-v2`)

> **Bối cảnh:** Dựa trên kết quả rà soát đối chiếu commit `f58b7a2` (nhánh `protocol-v2`) với 8 trang **Yêu cầu đồ án CS406 – Xử lý ảnh và Ứng dụng** (kiểm tra song song bằng AGY `Gemini 4 Carbon (High)` và Codex `gpt-6.2-astra` `high`, đã kiểm chứng trực tiếp từng dòng trên repo).
>
> **Đánh giá nhanh:** Cốt lõi kỹ thuật & thiết kế thực nghiệm đã đạt **Mức Tốt**, nhưng lần chỉnh báo cáo `f58b7a2` để lọt một số lỗi đồng bộ số liệu, thiếu hình ảnh và lỗi chạy tái lập trên máy sạch. Tài liệu này liệt kê **đúng các chỗ cần sửa + thứ tự lệnh chạy lại trên máy có dữ liệu thật (`RailEye3D` + `danger_zone`)** trước khi xuất PDF nộp và push lên GitHub.

---

## Phần A — Lỗi Nghiêm Trọng (`P0`) — Bắt buộc sửa trước khi nộp

### [ ] P0.1. Sửa lỗi crash `FileNotFoundError` ở `g2.py` / `g3.py` & bổ sung tính đúng CI 95% cho Baseline `YOLO11m`

**Vấn đề hiện tại:**
1. [railguard/g2.py](../railguard/g2.py) (`L82–84`, `L99–101`) và [railguard/g3.py](../railguard/g3.py) (`L59–61`, `L74–76`) copy thẳng cache từ `outputs/real_eval/ablation_v3/cache/det_yolo11m.pkl` mà không kiểm tra tồn tại -> nếu máy mới chạy theo thứ tự `README.md` (`g2` -> `g3` trước `ablation`) sẽ **crash ngay `FileNotFoundError`**.
2. [docs/BAO_CAO.md](../docs/BAO_CAO.md) (`L17`, `L375`) và [README.md](../README.md) (`L37`) đã đổi Baseline sang **`YOLO11m + CĐ-chọn`** (`F1 = 0.601`, chênh **`+0.151`**), nhưng khoảng tin cậy 95% **`+0.100 đến +0.211`** vẫn là số chép lại từ phép so với **`YOLO11n + CĐ-chọn`** (`+0.157`) tại `g3.py:L73`.

**Cách sửa trong code:**
- Trong **`railguard/g2.py`** (`L82–84`): chỉ copy cache khi file tồn tại (nếu chưa có thì `run_ablation` tự chạy YOLO để tạo cache):
  ```python
  src = PREV_CACHE / f"det_{Path(DET).stem}.pkl"
  if src.exists() and not (cache / src.name).exists():
      shutil.copyfile(src, cache / src.name)
  ```
- Trong **`railguard/g3.py`**:
  1. Ở `L59–61`: chỉ copy khi `(PREV / "cache").exists()`.
  2. Ở `L73`: **thêm phép so sánh cặp với `yolo11m+auto`** để ra đúng CI 95% cho `+0.151`:
     ```python
     refs = [
         ("vs_base_same_M2_yolo11m", frame_counts(pred(abl, "yolo11m+auto"))),
         ("vs_base_same_M2_yolo11n", frame_counts(pred(abl, "yolo11n+auto"))),
     ]
     ```
  3. Ở `L74–76`: chỉ so sánh với `prev` (`ablation_v3`) nếu file CSV thật sự tồn tại:
     ```python
     if prev is not None:
         old_final_csv = prev / "test" / "yolo11m+auto+R+F+P+H" / "predictions.csv"
         old_base_csv = prev / "test" / "yolo11n+auto" / "predictions.csv"
         if old_final_csv.exists():
             refs.append(("vs_old_final_default_M2", frame_counts(pd.read_csv(old_final_csv))))
         if old_base_csv.exists():
             refs.append(("vs_old_base_default_M2", frame_counts(pd.read_csv(old_base_csv))))
     ```
- Sau khi chạy lại `railguard g3` (xem Phần D), lấy đúng `ci95` của `vs_base_same_M2_yolo11m` cập nhật vào:
  - `docs/BAO_CAO.md` dòng `17` và dòng `375`
  - `README.md` dòng `37`

---

### [ ] P0.2. Đồng bộ kết quả thí nghiệm Đổi chiều (`G5`) giữa code `g5.py` và `BAO_CAO.md`

**Vấn đề hiện tại:**
- [docs/BAO_CAO.md](../docs/BAO_CAO.md) mục `6.5` (`L495–505`) ghi: *"detector cố định YOLO11m"*, `F1 trên test = 0.963`, `So với baseline trên test = 0.000`.
- Nhưng lệnh `railguard g5-swap` ([railguard/g5.py](../railguard/g5.py) -> `g2.py:L105–107`) chạy chọn lại trong cả 5 cỡ YOLO11 (`n/s/m/l/x`), chọn ra **`YOLO11n + R + F + P + H`** với **`F1 test = 0.949` (`Δ = −0.013`)** — khớp [docs/RESULTS.md](../docs/RESULTS.md) (`L438–445`), [docs/PROTOCOL_V2.md](../docs/PROTOCOL_V2.md) (`L239–246`) và [docs/GIAI_THICH.md](../docs/GIAI_THICH.md) (`L306–307`).

**Chọn 1 trong 2 cách để đồng bộ 100% code ↔ báo cáo:**
- **Cách 1 (Khuyến nghị — giữ nhất quán với toàn bộ `BAO_CAO.md` đang cố định `YOLO11m`):**
  - Thêm tham số `detectors` vào `g2.run(...)` và `g3.run(...)` (hoặc cố định `detectors=("yolo11m.pt",)` trong `g5.py`), chạy lại `railguard g5-swap --jobs 12` để tái lập đúng `F1 = 0.963`, `Δ = 0.000`.
  - Cập nhật lại bảng đổi chiều tương ứng trong `docs/GIAI_THICH.md` (`L306–307`) và ghi chú rõ trong `docs/RESULTS.md` / `docs/PROTOCOL_V2.md`.
- **Cách 2 (Giữ nguyên code `g5.py` hiện tại chọn lại 5 cỡ YOLO11):**
  - Sửa lại bảng mục `6.5` trong `docs/BAO_CAO.md` (`L495–505`) thành `YOLO11n`, `F1 = 0.949`, `Δ = −0.013` (có thể thêm 1 câu ghi chú: *"nếu cố định YOLO11m thì đạt 0.963"*).

---

### [ ] P0.3. Sinh đủ 3 hình RailEye3D đang bị gãy link trong `docs/BAO_CAO.md`

**Vấn đề hiện tại:**
- 3 hình sau không tồn tại trên repo (do thư mục `docs/figures/raileye3d/` bị `.gitignore` ở dòng `27` để tuân thủ giấy phép phi thương mại của RailEye3D):
  - **Hình 1:** `docs/figures/raileye3d/stations.jpg` (`BAO_CAO.md:L154`)
  - **Hình 3:** `docs/figures/raileye3d/pipeline_steps.jpg` (`BAO_CAO.md:L241`)
  - **Hình 7:** `docs/figures/raileye3d/failure_cases.jpg` (`BAO_CAO.md:L553`)

**Cách xử lý:**
1. Trên máy có ảnh RailEye3D, sau khi chạy xong `g3`/`g4`, chạy:
   ```powershell
   .\.venv\Scripts\python.exe scripts/make_report_figures.py
   ```
2. Kiểm tra đủ cả 7 file ảnh trong `docs/figures/` và `docs/figures/raileye3d/` rồi **export bản PDF báo cáo nộp chính thức trực tiếp từ máy đó** để toàn bộ 8 hình hiển thị đầy đủ, không gãy ảnh nào.
3. Trong `docs/BAO_CAO.md` (ngay đầu báo cáo hoặc mục 3), thêm 1 dòng ghi chú ngắn: *"Các hình chứa khung ảnh gốc RailEye3D (`figures/raileye3d/*`) chỉ có trong bản PDF nộp bài và được sinh bằng `scripts/make_report_figures.py`, không lưu công khai trên GitHub theo giấy phép dữ liệu."*

---

### [ ] P0.4. Sửa thứ tự lệnh tái lập trong `README.md` và `BAO_CAO.md` (Phụ lục D)

**Vấn đề hiện tại:**
- [README.md](../README.md) (`L149`) và [docs/BAO_CAO.md](../docs/BAO_CAO.md) (`L715`) viết:
  ```powershell
  railguard ablation --detectors yolo11m.pt --jobs 4 --out outputs/real_eval/ablation_v3
  ```
  - Đặt sau `g2`/`g3` và thiếu `yolo11n.pt` (khiến lệnh cũ không tạo đủ kết quả đối chứng v1).

**Cách sửa:**
- Sau khi sửa `g2.py` & `g3.py` ở mục **P0.1**, sửa lại dòng lệnh `ablation` ở cả `README.md:L149` và `docs/BAO_CAO.md:L715` (và đưa lên trước `g2` nếu muốn dùng lại cache CPU) thành:
  ```powershell
  railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3
  ```

---

## Phần B — Lỗi Nên Sửa Trước Khi Nộp (`P1`)

### [ ] P1.1. Bổ sung trích dẫn `[15]` trong thân `docs/BAO_CAO.md` (quy định bắt buộc Mục 13)
- Tài liệu `[15] G. Bradski. The OpenCV Library. 2000` (`BAO_CAO.md:L630`) hiện có **0 lượt cite** trong thân bài (18 tài liệu còn lại đều đã được cite).
- **Sửa:** Tại `docs/BAO_CAO.md:L101`, đổi `OpenCV hiện thực bản xác suất [5]` thành `OpenCV [15] hiện thực bản xác suất [5]` (và/hoặc thêm `[15]` ở `L359` cạnh `OpenCV 4.14.0`).

### [ ] P1.2. Chụp **Hình 8** giao diện Demo & xóa comment `TODO`
- Tại `docs/BAO_CAO.md:L569` còn sót dòng:
  `<!-- TODO: chèn Hình 8, ảnh chụp giao diện demo (kết quả + các bước trung gian). -->`
- **Sửa:**
  1. Chạy `.\.venv\Scripts\python.exe -m railguard demo`.
  2. Chạy thử trên 1 ảnh (nên chọn 1 ảnh ga Moscow thuộc giấy phép **CC BY 4.0** để commit thẳng lên Git được mà không vướng bản quyền RailEye3D, hoặc chụp ảnh Fels cho bản PDF).
  3. Lưu ảnh vào `docs/figures/demo_ui.png`, thay dòng `TODO` ở `L569` bằng `![Hình 8](figures/demo_ui.png)` kèm caption mô tả.

### [ ] P1.3. Sửa chi tiết augmentation sai kỹ thuật ở `YOLO11n-seg`
- Tại `docs/BAO_CAO.md:L344` đang liệt kê `random erasing 0.4` cho `YOLO11n-seg`.
- Trong Ultralytics (`ultralytics/cfg/default.yaml:L133`), tham số `erasing: 0.4` **chỉ áp dụng cho `ClassificationDataset`**, không chạy trong task segmentation.
- **Sửa:** Xóa cụm `, random erasing 0.4` tại `docs/BAO_CAO.md:L344`.

### [ ] P1.4. Commit file bằng chứng `DECISIONS.txt` (và `labels_frozen.sha256` nếu có)
- Cả `README.md:L123` và `docs/BAO_CAO.md:L323, L722` đều dẫn chứng `outputs/real_eval/DECISIONS.txt` để chứng minh không chỉnh quy tắc sau khi xem test, nhưng cả thư mục `outputs/` bị `.gitignore` nên giảng viên mở repo không thấy file này.
- **Sửa:** Copy `outputs/real_eval/DECISIONS.txt` (và `labels_frozen.sha256` nếu có trên máy có data) sang `docs/DECISIONS.txt` (chỉ là text vài KB, không chứa ảnh bản quyền), commit lên repo và cập nhật đường dẫn trong `README.md` & `docs/BAO_CAO.md`.

### [ ] P1.5. Hoàn thiện khai báo thư viện trong `pyproject.toml` & `requirements.txt`
- `railguard/confusion.py`, `railguard/detector_eval.py`, `scripts/make_report_figures.py` đều `import matplotlib`, nhưng `pyproject.toml` chưa khai báo `matplotlib`.
- `requirements.txt` hiện chỉ có `-e .` (thiếu `ultralytics`) -> nếu giảng viên gõ `pip install -r requirements.txt` theo thói quen sẽ không chạy được `railguard demo`.
- **Sửa:**
  - Trong `pyproject.toml`: thêm `"matplotlib>=3.7"` vào `[project.optional-dependencies]` (`vision` hoặc `dependencies`).
  - Trong `requirements.txt`: đổi thành `-e .[vision]` (hoặc ghi chú rõ đầu file rằng cần chạy `pip install -r requirements-full.txt`).

### [ ] P1.6. Chỉnh lại mô tả keyframe của Fels & điền tên `annotator`
- File [labels/lines/red-04-01-front-left.json](../labels/lines/red-04-01-front-left.json) thực tế có **1 keyframe (`frame: 15`)** + `272` frame duyệt mắt (`reviewed`), còn `red-00-00-front-left.json` có **3 keyframe (`0, 15, 90`)** + `34` frame duyệt mắt, và cả hai đều đang để `"annotator": ""`.
- **Sửa:**
  - Cập nhật `docs/BAO_CAO.md:L162` ghi minh bạch giống `RESULTS.md:L81` (*"Stockerau 3 keyframe, Fels 1 keyframe do góc camera ổn định, sau đó kiểm tra mắt đủ 37/37 và 273/273 frame"*).
  - Điền tên người gán vào trường `"annotator"` trong 2 file JSON (lưu ý: nếu đã tính `labels_frozen.sha256` trước đó thì cân nhắc giữ nguyên nội dung JSON để không đổi SHA-256, chỉ sửa mô tả trong `BAO_CAO.md`).

---

## Phần C — Tối Ưu Thêm & Đồng Bộ Ôn Bảo Vệ (`P2`)

- [ ] **Đồng bộ `docs/GIAI_THICH.md` với `docs/BAO_CAO.md`:** Cập nhật lại `L187`, `L192`, `L294`, `L306–307`, `L409` của `docs/GIAI_THICH.md` cho thống nhất hoàn toàn 1 Baseline duy nhất (`YOLO11m + CĐ-chọn`, `F1 = 0.601`, `+0.151`) và số liệu đổi chiều `G5`, tránh trường hợp các thành viên trong nhóm trả lời lệch nhau khi bảo vệ.
- [ ] **Đồng bộ 1 ca UNKNOWN dưới Hình 4 (`BAO_CAO.md:L389` vs `L526–527`):** Đổi *"19 ở frame UNKNOWN"* ở `L389` thành *"19 bị phán UNKNOWN (18 ở frame không có vạch, 1 có chân ngoài ảnh)"*.
- [ ] **Xóa tài liệu cũ bị hỏng trong `configs/README.md` (`L7`):** Xóa đoạn hướng dẫn `streamlit run app.py` (không còn tồn tại), thay bằng `railguard calibrate` / `railguard demo`.
- [ ] **Sửa docstring sai lệnh ở `railguard/footpoint_eval.py` (`L3`):** Đổi `railguard footpoint` -> `python -m railguard.footpoint_eval`.
- [ ] **Thêm 1–2 ảnh mẫu hợp lệ bản quyền (CC BY 4.0) cho Web Demo (`railguard/demo_app.py`):** Hiện cả 8 ảnh mẫu đều lấy từ `data/red-*` (RailEye3D), nên trên máy giảng viên không có bộ ảnh RailEye3D thì danh sách mẫu sẽ trống. Nên kèm sẵn 1–2 ảnh mẫu từ `danger_zone` (CC BY 4.0) trong repo làm mẫu dự phòng để mở `railguard demo` là bấm chạy thử được ngay.
- [ ] **Lưu ý 2 câu hỏi kỹ thuật sâu cho cả nhóm khi bảo vệ:**
  1. Bước **F** (`estimate_safety_line` trong `railguard/single_image.py:L86–87`) **luôn dùng không gian màu HSV** (`paint_mask` mặc định `hsv`), kể cả khi M2 chính chạy `lab_hough_ransac` (LAB).
  2. Không phải cả 7 phương pháp M2 đều chạy RANSAC: `hsv_canny_hough` / `lab_canny_hough` fit trực tiếp từng đoạn Hough, `*_cluster` dùng Union-Find + weighted SVD, chỉ `*_ransac` và `hybrid_region_evidence` mới chạy 2-point RANSAC.

---

## Phần D — Trình Tự Lệnh Chạy Lại Đầy Đủ Trên Máy Có Data

Sau khi sửa xong mã nguồn ở **Phần A & B**, chạy lần lượt các lệnh sau tại thư mục gốc repo (PowerShell, đã cài `.venv` đầy đủ):

```powershell
# 0. Kiểm tra unit test sạch trước khi chạy thực nghiệm
.\.venv\Scripts\python.exe -m pytest -q

# 1. Chuẩn bị manifest & splits (nếu chưa có data/processed/splits.csv và splits_swap.csv)
.\.venv\Scripts\python.exe -m railguard prepare --annotations data/annotations/raileye3d_dataset --images data --out data/processed/manifest.csv
.\.venv\Scripts\python.exe -m railguard audit   --manifest data/processed/manifest.csv --out outputs/data_audit.json
.\.venv\Scripts\python.exe -m railguard split   --manifest data/processed/manifest.csv --out data/processed/splits.csv
.\.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('data/processed/splits.csv',dtype=str,keep_default_na=False); d['split']=d['split'].map({'val':'test','test':'val'}).fillna(d['split']); d.to_csv('data/processed/splits_swap.csv',index=False)"

# 2. (Nếu chưa có kết quả G1/G1b trên máy; nếu đã có outputs/real_eval/m2_select/ và seg_m2/ thì bỏ qua bước này)
.\.venv\Scripts\python.exe -m railguard m2-select --jobs 12
# (Nếu cần train lại đối chứng YOLO11n-seg trên GPU):
# .\.venv\Scripts\python.exe -m railguard seg-m2 export
# .\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0
# .\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0

# 3. Chạy ablation v1 (đủ 5 cỡ detector) để tạo cache CPU + mốc đối chứng v1
.\.venv\Scripts\python.exe -m railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3

# 4. Chạy lại G2 -> G3 (lấy CI 95% mới cho vs_base_same_M2_yolo11m) -> G4 -> G5
.\.venv\Scripts\python.exe -m railguard g2 --jobs 12
.\.venv\Scripts\python.exe -m railguard g3 --jobs 12
.\.venv\Scripts\python.exe -m railguard g4 --jobs 12
.\.venv\Scripts\python.exe -m railguard g5-swap --jobs 12

# 5. Chạy lại các module phân tích bổ sung (nếu muốn làm mới hình/bảng)
.\.venv\Scripts\python.exe -m railguard.confusion
.\.venv\Scripts\python.exe -m railguard.station_compare
.\.venv\Scripts\python.exe -m railguard.detector_eval
.\.venv\Scripts\python.exe -m railguard.preprocess_eval
.\.venv\Scripts\python.exe -m railguard.footpoint_eval

# 6. Sinh lại toàn bộ hình báo cáo (bao gồm cả 3 hình docs/figures/raileye3d/*.jpg)
.\.venv\Scripts\python.exe scripts/make_report_figures.py

# 7. Kiểm tra khớp 310/310 frame cho Web Demo & chụp Hình 8
.\.venv\Scripts\python.exe -m railguard demo --check
.\.venv\Scripts\python.exe -m railguard demo
```

### Checklist chốt trước khi xuất PDF & `git push`
- [ ] `pytest -q` pass 100%.
- [ ] `railguard demo --check` báo `310/310 frames identical`.
- [ ] Toàn bộ 8 hình (`Hình 1` → `Hình 8`) hiển thị đủ trong bản PDF nộp bài, không còn chữ `TODO`.
- [ ] Đủ 19/19 tài liệu tham khảo `[1]–[19]` đều được cite trong thân `docs/BAO_CAO.md` (không sót `[15]`).
- [ ] CI 95% của `+0.151` (so với `YOLO11m + CĐ-chọn`) và bảng Đổi chiều `G5` khớp 100% giữa `g3.json`, `g5_swap`, `BAO_CAO.md`, `README.md`, `GIAI_THICH.md`.
- [ ] File `docs/DECISIONS.txt` đã được commit vào repo.
