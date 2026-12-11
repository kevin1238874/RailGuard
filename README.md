# RailGuard: phát hiện hành khách vượt vạch an toàn sân ga từ một ảnh

**CS406 · Xử lý ảnh và Ứng dụng.** Từ **một ảnh RGB** của camera gắn trên thân tàu, hệ thống dò vạch an toàn bằng xử lý ảnh cổ điển, phát hiện người bằng YOLO11m, rồi phán từng người là **SAFE / DANGER / UNKNOWN**.

- **Báo cáo:** [docs/BAO_CAO.md](docs/BAO_CAO.md)
- Tài liệu làm việc (số liệu chi tiết, protocol, giải thích; dùng cách gọi cũ "v1/v2", "M2" = bộ dò vạch): [docs/RESULTS.md](docs/RESULTS.md), [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md), [docs/GIAI_THICH.md](docs/GIAI_THICH.md)

> Prototype học thuật, không dùng cho hệ thống an toàn thực tế.

## 1. Project

| | |
|---|---|
| **Input** | Một ảnh RGB 1088×1920 của camera gắn trên tàu, kèm phía đường ray trong ảnh (thông số lắp camera) |
| **Output** | Mỗi người: SAFE / DANGER / UNKNOWN; mỗi frame: có cần cảnh báo hay không; ảnh kết quả |
| **Đánh giá** | Nhãn `beyond_safety_line` của RailEye3D; F1 theo người (chính), F1 theo frame |

**Pipeline 5 khối** (chi tiết: báo cáo, mục 4):

```
① Tiền xử lý (thu nhỏ về cạnh ngắn 600 px, LAB, Gauss, ngưỡng thích nghi, hình thái học)
   ─► ② Phát hiện người: YOLO11m (COCO, không fine-tune) ─► box + điểm chân
   ─► ③ Dò vạch (OpenCV): mặt nạ màu (không có sơn → dải tối) → Canny → P: xoá cạnh trong box người
         → Hough → RANSAC → chọn cặp (L, E) theo điểm tụ; không có E → F: chỉ dò L
               ─► ④ Hậu xử lý: R loại bóng phản chiếu; H ước lượng E theo chiều cao người khi chỉ có L
               ─► ⑤ Phán quyết: chân vượt L → DANGER; không có vạch → UNKNOWN (không mặc định SAFE)
```

**Kết quả trên ga test Fels** (273 frame, 1039 người, 385 người vi phạm; code khoá bằng mã băm, chấm **một lần**):

| Phương pháp | Precision | Recall | F1 |
|---|---|---|---|
| Baseline: YOLO11m + bộ dò vạch, không có P/F/R/H | 0.743 | 0.504 | 0.601 |
| Đối chứng: YOLO11m + bộ dò vạch học được (YOLO11n-seg) + P/F/R/H | 0.980 | 0.626 | 0.764 |
| **Đề xuất: YOLO11m + bộ dò vạch cổ điển + P/F/R/H** | **0.971** | **0.613** | **0.752** |

- Đề xuất hơn baseline **+0.151** F1 (CI 95% +0.094 đến +0.204). Theo frame: không có báo động sai nào (precision 1.000, recall 0.895).
- Đối chứng nhỉnh hơn 0.012 nhưng không có ý nghĩa thống kê, và bộ dò học được chỉ tìm ra vùng ở 8/273 frame; phần còn lại đi qua bước F của bộ dò cổ điển (báo cáo, mục 6.1).

## 2. Installation

Python 3.10–3.12. Mọi số liệu trong báo cáo chạy trên **CPU**: Windows 11, Python 3.11.7, PyTorch 2.15 (CPU), ultralytics 8.4.215, OpenCV 4.14.0.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-full.txt      # = pip install -e ".[vision,dev]"; requirements.txt giống vậy nhưng không có pytest
python -m pytest -q                       # unit test trên dữ liệu tổng hợp, không cần ảnh thật
```

Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate`, các lệnh còn lại giữ nguyên.

**Trọng số YOLO** (`yolo11m.pt`, `yolo11n-seg.pt`, `yolo11m-pose.pt`) được Ultralytics tự tải về lần đầu dùng. Mã băm SHA-256 ghi trong [docs/RESULTS.md](docs/RESULTS.md), mục 3.

**GPU (tuỳ chọn):** chỉ dùng để train bộ dò vạch học được (YOLO11n-seg). Tạo môi trường riêng `.venv-gpu`, cài PyTorch bản CUDA theo hướng dẫn tại pytorch.org, rồi chạy `pip install -e ".[vision]"`.

## 3. Dataset

Thư mục `data/` không được commit. Cần chuẩn bị hai bộ dữ liệu sau.

| Tập | Dữ liệu | Dùng để |
|---|---|---|
| Train | danger_zone: 10 ga Moscow (336 ảnh); COCO (trọng số YOLO có sẵn) | Dò lưới ngưỡng bộ dò vạch; fine-tune bộ dò học được |
| Val | danger_zone: 2 ga (55 ảnh) + RailEye3D Stockerau (37 frame) | Chọn ngưỡng, bộ dò vạch, cỡ detector, `conf`, κ, bật/tắt P/F/R/H |
| Test | RailEye3D Fels (273 frame), chấm một lần; danger_zone: 2 ga (58 ảnh, chỉ chấm bộ dò vạch) | Kết quả chính thức |

Mọi tập chia **theo ga**, nên không có frame nào của cùng một video nằm ở hai tập.

### 3.1. RailEye3D: phát hiện vi phạm (val và test)

1. **Nhãn:** clone repo chính thức https://github.com/raileye3d/raileye3d_dataset vào `data/annotations/raileye3d_dataset/`.
2. **Ảnh:** không có trong repo nhãn. Xin ảnh từ tác giả theo hướng dẫn trong README của dataset (giấy phép phi thương mại, **không được chia sẻ lại**). Đặt ảnh thành `data/<sequence>/<frame>.png`.

| Vai trò | Ga | Sequence | Frame có nhãn | Người / người vi phạm |
|---|---|---|---|---|
| Val | Stockerau | `red-00-00-front-left` | 37 | 252 / 41 |
| Test | Fels | `red-04-01-front-left` | 273 | 1039 / 385 |

```powershell
railguard prepare --annotations data/annotations/raileye3d_dataset --images data --sequences red-00-00-front-left red-04-01-front-left --out data/processed/manifest.csv
railguard audit   --manifest data/processed/manifest.csv --out outputs/data_audit.json
railguard split   --manifest data/processed/manifest.csv --out data/processed/splits.csv
```

Lượt kiểm tra đổi chiều (val Fels, test Stockerau) cần thêm tập chia đảo vai trò:

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/processed/splits.csv',dtype=str,keep_default_na=False); d['split']=d['split'].map({'val':'test','test':'val'}).fillna(d['split']); d.to_csv('data/processed/splits_swap.csv',index=False)"
```

### 3.2. Nhãn vạch L/E tự gán (đã có trong repo)

RailEye3D không có toạ độ vạch, nên nhóm tự gán ba đường `L_safe`, `L_track` và `E` cho mỗi frame. Nhãn nằm ở [labels/lines/](labels/lines/); quy ước gán xem [labels/lines/README.md](labels/lines/README.md). Công cụ gán: `railguard label-lines` (giao diện web).

Nhãn chỉ dùng để chọn trên val và chẩn đoán trên test. **Pipeline chạy thật không bao giờ dùng vạch gán tay.**

### 3.3. danger_zone: chọn ngưỡng và train bộ dò vạch

Roboflow Universe "Metro Detection" (CC BY 4.0, https://universe.roboflow.com/study-jzyvf): 640 ảnh từ 14 ga tàu điện ngầm Moscow, nhãn polygon vùng nguy hiểm, kèm toạ độ L/E suy ra từ polygon và file chia theo ga (`split.json`: 10 ga train / 2 val / 2 test).

Giải nén `danger_zone.zip` rồi đổi tên thư mục gốc `goi/` thành `data/danger_zone/`:

```text
data/danger_zone/data/train/*.jpg, nhan/danger_zone_L_E_coordinates.csv, nhan/split.json
```

## 4. Training

YOLO11m dùng trọng số COCO có sẵn, **không fine-tune**. Phần "training" gồm hai việc, đều trên danger_zone:

```powershell
# Bộ dò vạch cổ điển: dò lưới 63 bộ ngưỡng trên train, giữ top 5, chọn trên val (CPU, khoảng 1.5–2 giờ)
railguard m2-select --jobs 12

# Bộ dò vạch học được (đối chứng): fine-tune YOLO11n-seg tô vùng nguy hiểm (GPU, khoảng 17 phút)
railguard seg-m2 export
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0
```

Không có GPU: thay `--device 0` bằng `--device cpu` (train chậm hơn nhiều), hoặc đặt sẵn trọng số đã train vào `outputs/real_eval/seg_m2/train/weights/best.pt` rồi bỏ qua bước train.

Tham số train YOLO11n-seg (optimizer, learning rate, loss, epoch, augmentation): báo cáo, mục 5.3. Mọi quy tắc chọn được khai báo kèm thời điểm **trước khi chạy** trong nhật ký quyết định [docs/DECISIONS.txt](docs/DECISIONS.txt) (bản sao của `outputs/real_eval/DECISIONS.txt`); mã băm chốt nhãn vạch: [docs/labels_frozen.sha256](docs/labels_frozen.sha256).

## 5. Testing

Chạy theo thứ tự, sau khi đã chạy xong mục 4 (G2 cần kết quả của `m2-select` và trọng số YOLO11n-seg); mỗi lệnh ghi kết quả vào `outputs/real_eval/`.

```powershell
# 0. Mốc CĐ-tay (phụ lục A; cột CĐ-tay mục 6.3, bảng 2×2 mục 6.4). Chạy trước G2/G3:
#    G2/G3 dùng lại cache YOLO trên CPU của lượt này, và G3 so với cấu hình CĐ-tay
railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3
# 1. Chọn trên val (Stockerau): bộ dò vạch, cỡ detector, bật/tắt P/F/R/H
railguard g2 --jobs 12
# 2. Khoá code bằng mã băm, chấm Fels (test) MỘT lần  → bảng chính, mục 6.1
railguard g3 --jobs 12
# 3. Phân tích lỗi trên Fels (không đổi phương pháp)  → mục 7, ảnh ở outputs/real_eval/g4/renders/
railguard g4 --jobs 12
# 4. Đổi chiều: val Fels, test Stockerau  → mục 6.5
railguard g5-swap --jobs 12

# Phân tích bổ sung (chỉ đọc kết quả hoặc chỉ để báo cáo)
python -m railguard.confusion          # confusion matrix, mục 6.1
python -m railguard.station_compare    # cổ điển hay học được theo từng ga, mục 6.2 (RQ1)
python -m railguard.detector_eval      # AP@0.5 và đường PR của YOLO11m, mục 6.4 (RQ3)
python -m railguard.preprocess_eval    # CLAHE, gamma: phụ lục B
python -m railguard.footpoint_eval     # điểm chân bằng mắt cá: phụ lục C

# Giai đoạn phát triển (phụ lục A): bảy biến thể bộ dò vạch với ngưỡng chỉnh tay, bảng 2×2 với YOLO11n
railguard eval-lines --method all --jobs 4 --out outputs/real_eval/line_eval
railguard eval-factorial --boundary-method hsv_canny_hough --out outputs/real_eval/factorial_test_hsv_canny_hough

# Hình trong báo cáo
python scripts/make_report_figures.py            # cần ảnh RailEye3D
python scripts/make_report_figures.py ablation   # chỉ hình ablation, không cần ảnh
```

Các hình có ảnh RailEye3D (`docs/figures/raileye3d/`) không được commit vì giấy phép dữ liệu không cho chia sẻ lại; trên GitHub, chúng hiện là ảnh hỏng trong `docs/BAO_CAO.md`. Bản PDF nộp bài được xuất trên máy có dữ liệu, sau khi chạy `make_report_figures.py`.

Mỗi lượt chạy ghi `metrics.json`, `predictions.csv` và `failure_cases.csv`. Chạy lại với cùng nhãn và cùng trọng số cho lại đúng các con số trong báo cáo; riêng YOLO11n-seg train trên GPU có thể lệch nhẹ giữa các máy.

## 6. Demo

```powershell
railguard demo           # mở http://127.0.0.1:8502/
railguard demo --check   # chạy lại pipeline của demo trên 310 frame val/test; phải khớp kết quả đánh giá 310/310
```

1. Tải ảnh lên, hoặc chọn 1 trong 8 ảnh mẫu (ảnh mẫu lấy từ RailEye3D, cần có dữ liệu trên máy).
2. Chọn phía đường ray.
3. Bấm **Phân tích**. Mỗi ảnh mất khoảng 1–2 s trên CPU.

Trang hiển thị kết luận của frame; ảnh kết quả của hệ thống đề xuất, đặt cạnh baseline (cùng YOLO11m và bộ dò vạch, không có P/F/R/H) hoặc cùng hệ thống với ngưỡng chỉnh tay; các bước trung gian (số box, dò được vạch hay phải dùng F, số bóng phản chiếu bị R/H loại); kết luận cho từng người.

Demo dùng chung code với phần đánh giá ([railguard/final_pipeline.py](railguard/final_pipeline.py)).

## 7. Cấu trúc mã nguồn

Trong code, bộ dò vạch được gọi là **M2**.

```text
RailGuard/
├── railguard/
│   ├── raileye.py, splitting.py          # đọc nhãn RailEye3D, chia theo ga, kiểm tra rò rỉ
│   ├── preprocessing.py                  # tiền xử lý toàn ảnh (CLAHE, gamma...; thử nghiệm, không dùng)
│   ├── detection.py                      # khối ②: YOLO11 bbox / pose
│   ├── boundaries.py, line_models.py     # khối ③: mặt nạ màu, Canny, Hough/RANSAC, điểm tụ
│   ├── single_image.py                   # bước F, R, H
│   ├── geometry.py, pipeline.py          # khối ⑤: hình học L/E/Z, phán SAFE/DANGER/UNKNOWN, vẽ kết quả
│   ├── final_pipeline.py                 # cấu hình đề xuất (và cấu hình gốc, ngưỡng chỉnh tay), dùng chung cho đánh giá và demo
│   ├── danger_zone.py, m2_select.py      # dữ liệu Moscow, dò lưới ngưỡng bộ dò vạch
│   ├── seg_m2.py                         # bộ dò vạch học được (YOLO11n-seg)
│   ├── g2.py, g3.py, g4.py, g5.py        # chọn trên val, chấm test một lần, phân tích lỗi, đổi chiều
│   ├── line_labels.py, line_labeler.py, line_eval.py   # nhãn L/E tự gán và chấm bộ dò vạch
│   ├── evaluate.py, metrics.py           # chấm theo người/frame, ghép box theo IoU
│   ├── factor_eval.py, ablation.py       # bảng 2×2, ablation, bootstrap
│   ├── confusion.py, detector_eval.py    # confusion matrix; AP của detector
│   ├── station_compare.py, preprocess_eval.py, footpoint_eval.py   # các phân tích bổ sung
│   ├── demo_app.py, studio/              # web demo và công cụ gán nhãn
│   └── cli.py                            # các lệnh `railguard ...`
├── labels/lines/                         # nhãn L/E tự gán (JSON)
├── scripts/                              # vẽ hình báo cáo, sinh dữ liệu tổng hợp cho test
├── tests/                                # unit test
├── docs/                                 # báo cáo, tài liệu làm việc, hình
└── configs/                              # mẫu cấu hình
```

## 8. Nguồn tham khảo

- **RailEye3D:** M. Wallner, D. Steininger, V. Widhalm, M. Schörghuber, C. Beleznai. *RGB-D Railway Platform Monitoring and Scene Understanding for Enhanced Passenger Safety.* ICPR Workshops, 2021. [doi:10.1007/978-3-030-68787-8_47](https://doi.org/10.1007/978-3-030-68787-8_47). Nhãn: https://github.com/raileye3d/raileye3d_dataset
- **danger_zone:** Roboflow Universe, "Metro Detection", CC BY 4.0. https://universe.roboflow.com/study-jzyvf
- **YOLO11:** [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), trọng số huấn luyện trên COCO.
- **OpenCV:** Canny, Hough, các phép biến đổi màu.

Danh sách tài liệu tham khảo đầy đủ nằm trong [docs/BAO_CAO.md](docs/BAO_CAO.md). Repo không chứa ảnh RailEye3D hay trọng số mô hình.
