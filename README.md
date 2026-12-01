# RailGuard: phát hiện hành khách vượt vạch an toàn sân ga từ một ảnh

**CS406 · Xử lý ảnh và Ứng dụng.** Từ **một ảnh RGB** chụp bởi camera gắn trên thân tàu, hệ thống dò vạch an toàn bằng xử lý ảnh cổ điển, phát hiện người bằng YOLO11, rồi phán từng người là **SAFE / DANGER / UNKNOWN**.

- **Báo cáo:** [docs/BAO_CAO.md](docs/BAO_CAO.md)
- **Số liệu chi tiết:** [docs/RESULTS.md](docs/RESULTS.md)
- **Protocol train/val/test cho bộ dò vạch:** [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md)
- **Giải thích toàn bộ đồ án:** [docs/GIAI_THICH.md](docs/GIAI_THICH.md)

> Prototype học thuật, không dùng cho hệ thống an toàn thực tế.

## 1. Project

| | |
|---|---|
| **Input** | Một ảnh RGB 1088×1920 của camera gắn trên tàu, cùng phía đường ray trong ảnh (thông số lắp camera) |
| **Output** | Mỗi người: SAFE / DANGER / UNKNOWN; mỗi frame: có cần cảnh báo hay không; ảnh kết quả |
| **Đánh giá** | Nhãn `beyond_safety_line` của RailEye3D; F1 theo người (chính), F1 theo frame |

```
Ảnh ─► YOLO11m: box người
  │            │
  │            ▼ (P) che box người
  └────► Dò vạch (OpenCV): mặt nạ màu HSV/LAB → Canny → Hough/RANSAC → chọn cặp (L, E)
               │
               ├─ tìm được L và E ──► (R) loại bóng phản chiếu: chân bên kia E > 0.5 × bề rộng box
               └─ không tìm được ──► (F) chỉ dò L, E = biên ảnh ──► (H) E ≈ L + 0.507 × chiều cao box, rồi áp R
                                               │
                                               ▼
                           Phán quyết: chân vượt L → DANGER; không có vạch → UNKNOWN (không mặc định SAFE)
```

**Kết quả trên ga test Fels** (273 frame, 1039 người, 385 người vi phạm):

| Cấu hình | Precision | Recall | F1 |
|---|---|---|---|
| Gốc: YOLO11n + bộ dò vạch chỉnh tay | 0.842 | 0.527 | 0.649 |
| v1 (giai đoạn phát triển): YOLO11m + ngưỡng chỉnh tay + R + F + P + H | 0.963 | 0.667 | 0.788 *(dev-test)* |
| **v2 (protocol kiểm chứng): YOLO11m + ngưỡng chọn trên danger_zone + R + F + P + H** | **0.971** | **0.613** | **0.752** |

v2 là kết quả test chính thức: code được khoá bằng mã băm rồi chấm Fels đúng một lần. Theo frame, v2 không có báo động sai nào (precision 1.000, recall 0.895).

## 2. Installation

Python 3.10–3.12. Mọi số liệu trong báo cáo chạy trên **CPU**: Windows 11, Python 3.11.7, PyTorch 2.15 (CPU), ultralytics 8.4.215, OpenCV 4.14.0.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-full.txt      # = pip install -e ".[vision,dev]"
pip install matplotlib                    # chỉ cần để vẽ hình báo cáo
python -m pytest -q                       # unit test trên dữ liệu tổng hợp, không cần ảnh thật
```

Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate`, các lệnh còn lại giữ nguyên.

**Trọng số YOLO** (`yolo11n.pt`, `yolo11m.pt`, `yolo11m-pose.pt`, `yolo11n-seg.pt`...) được Ultralytics tự tải về lần đầu dùng. Mã băm SHA-256 được ghi trong [docs/RESULTS.md](docs/RESULTS.md), mục 3.

**GPU (tuỳ chọn):** chỉ dùng để train YOLO11n-seg. Tạo môi trường riêng `.venv-gpu` và cài PyTorch bản CUDA theo hướng dẫn tại pytorch.org, rồi chạy `pip install -e ".[vision]"`.

## 3. Dataset

Thư mục `data/` không được commit. Cần chuẩn bị hai bộ dữ liệu sau.

### 3.1. RailEye3D: phát hiện vi phạm (val và test)

1. **Nhãn:** clone repo chính thức https://github.com/raileye3d/raileye3d_dataset vào `data/annotations/raileye3d_dataset/`.
2. **Ảnh:** không có trong repo nhãn. Xin ảnh từ tác giả theo hướng dẫn trong README của dataset (giấy phép phi thương mại, **không được chia sẻ lại**). Đặt ảnh thành `data/<sequence>/<frame>.png`.

Hai sequence được dùng:

| Vai trò | Ga | Sequence | Frame có nhãn | Người / người vi phạm |
|---|---|---|---|---|
| Val | Stockerau | `red-00-00-front-left` | 37 | 252 / 41 |
| Test | Fels | `red-04-01-front-left` | 273 | 1039 / 385 |

```powershell
railguard prepare --annotations data/annotations/raileye3d_dataset --images data --out data/processed/manifest.csv
railguard audit   --manifest data/processed/manifest.csv --out outputs/data_audit.json
railguard split   --manifest data/processed/manifest.csv --out data/processed/splits.csv
```

`split` chia **theo ga/sequence** (Stockerau là val, Fels là test, các sequence khác bị loại), nên không có frame nào của cùng một video nằm ở hai tập.

Lượt kiểm tra đổi chiều (G5) cần thêm tập chia đảo vai trò val/test:

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/processed/splits.csv',dtype=str,keep_default_na=False); d['split']=d['split'].map({'val':'test','test':'val'}).fillna(d['split']); d.to_csv('data/processed/splits_swap.csv',index=False)"
```

### 3.2. Nhãn vạch L/E tự gán (đã có trong repo)

RailEye3D không có toạ độ vạch, nên nhóm tự gán ba đường `L_safe`, `L_track` và `E` cho mỗi frame. Nhãn nằm ở [labels/lines/](labels/lines/); quy ước gán xem [labels/lines/README.md](labels/lines/README.md).

Nhãn chỉ dùng để chọn trên val và chẩn đoán trên test, không dùng để train. Công cụ gán: `railguard label-lines` (giao diện web).

### 3.3. danger_zone: chọn ngưỡng bộ dò vạch (protocol v2)

Roboflow Universe "Metro Detection" (CC BY 4.0): 640 ảnh từ 14 ga tàu điện ngầm Moscow, có nhãn polygon vùng nguy hiểm, kèm toạ độ L/E suy ra từ polygon và file chia theo ga (`split.json`: 10 ga train / 2 val / 2 test).

Giải nén `danger_zone.zip` rồi đổi tên thư mục gốc `goi/` thành `data/danger_zone/`. Cấu trúc sau khi giải nén:

```text
data/danger_zone/data/train/*.jpg, nhan/danger_zone_L_E_coordinates.csv, nhan/split.json
```

## 4. Training: chọn tham số bằng dữ liệu (protocol v2, G1)

Hệ thống cuối **không train mạng nơ-ron**: YOLO11 dùng trọng số COCO có sẵn. "Training" ở đây gồm hai việc:

```powershell
# G1: dò lưới 63 tổ hợp ngưỡng bộ dò vạch trên danger_zone train, chọn trên danger_zone val + Stockerau (CPU, khoảng 1.5–2 giờ)
railguard m2-select --jobs 12

# G1b (đối chứng): train YOLO11n-seg tô vùng nguy hiểm trên danger_zone (GPU, khoảng 17 phút)
railguard seg-m2 export
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0
```

Tham số train YOLO11n-seg (optimizer, learning rate, loss, augmentation) được ghi trong [docs/BAO_CAO.md](docs/BAO_CAO.md), mục 5.4. Mọi quy tắc chọn đều được khai báo kèm thời điểm **trước khi chạy**, trong `outputs/real_eval/DECISIONS.txt`.

## 5. Testing

```powershell
# Giai đoạn phát triển (v1): đánh giá bộ dò vạch bằng nhãn tự gán, bảng 2x2, ablation R/F/P/H và cỡ detector
railguard eval-lines --method all --jobs 4 --out outputs/real_eval/line_eval
railguard eval-factorial --boundary-method hsv_canny_hough --out outputs/real_eval/factorial_test_hsv_canny_hough
railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3

# Protocol v2 (chạy sau G1)
railguard g2 --jobs 12         # chọn bộ dò vạch và cấu hình trên Stockerau (val)
railguard g3 --jobs 12         # khoá code bằng mã băm, chấm Fels (test) MỘT lần
railguard g4 --jobs 12         # phân tích lỗi trên Fels, ảnh minh hoạ trong outputs/real_eval/g4/renders/
railguard g5-swap --jobs 12    # đổi chiều: val Fels, test Stockerau
python -m railguard.footpoint_eval   # so sánh điểm chân: tâm đáy box hay mắt cá (YOLO11m-Pose)
python -m railguard.station_compare  # cổ điển hay học được: so sánh 3 bộ dò vạch theo từng ga
python -m railguard.preprocess_eval  # tiền xử lý toàn ảnh (CLAHE, gamma) trên Stockerau

# Hình trong báo cáo (cần ảnh RailEye3D và outputs/ của các lệnh trên)
python scripts/make_report_figures.py
```

Mỗi lượt chạy ghi `metrics.json`, `predictions.csv` và `failure_cases.csv` vào `outputs/real_eval/`. Chạy lại với cùng nhãn và cùng trọng số sẽ cho lại đúng các con số trong báo cáo. Riêng YOLO-seg train trên GPU có thể lệch nhẹ giữa các máy.

## 6. Demo

```powershell
railguard demo           # mở http://127.0.0.1:8502/
railguard demo --check   # chạy lại pipeline của demo trên 310 frame val/test; phải khớp kết quả test 310/310
```

1. Tải ảnh lên, hoặc chọn 1 trong 8 ảnh mẫu.
2. Chọn phía đường ray.
3. Bấm **Phân tích**. Mỗi ảnh mất khoảng 1–2 s trên CPU.

Trang hiển thị:
- kết luận của frame;
- ảnh kết quả của cấu hình v2, đặt cạnh cấu hình gốc hoặc v1;
- các bước trung gian (số box, dò được vạch hay phải dùng F, số bóng phản chiếu bị loại);
- kết luận cho từng người.

Demo dùng chung code với phần đánh giá ([railguard/final_pipeline.py](railguard/final_pipeline.py)).

## 7. Cấu trúc mã nguồn

```text
RailGuard/
├── railguard/
│   ├── raileye.py, splitting.py          # đọc nhãn RailEye3D, chia theo sequence, kiểm tra rò rỉ
│   ├── boundaries.py, line_models.py     # bộ dò vạch: mặt nạ màu, Canny, Hough/RANSAC, điểm tụ
│   ├── detection.py                      # YOLO11 bbox / pose
│   ├── geometry.py, pipeline.py          # hình học L/E/Z, phán SAFE/DANGER/UNKNOWN, vẽ kết quả
│   ├── single_image.py                   # các luật F, R, H
│   ├── final_pipeline.py                 # cấu hình cuối (v2, v1, gốc), dùng chung cho đánh giá và demo
│   ├── line_labels.py, line_labeler.py, line_eval.py   # nhãn L/E tự gán và chấm bộ dò vạch
│   ├── evaluate.py, metrics.py           # chấm theo người/frame, ghép box theo IoU
│   ├── factor_eval.py, ablation.py       # bảng 2x2, ablation, bootstrap
│   ├── danger_zone.py, m2_select.py, seg_m2.py   # protocol v2: dữ liệu Moscow, G1, YOLO-seg
│   ├── g2.py, g3.py, g4.py, g5.py        # protocol v2: G2–G5
│   ├── footpoint_eval.py, station_compare.py   # so sánh điểm chân; so sánh bộ dò vạch theo từng ga
│   ├── preprocess_eval.py                # kiểm tra tiền xử lý toàn ảnh (CLAHE, gamma)
│   ├── demo_app.py, studio/              # web demo và công cụ gán nhãn
│   └── cli.py                            # các lệnh `railguard ...`
├── labels/lines/                         # nhãn L/E tự gán (JSON)
├── scripts/                              # vẽ hình báo cáo, sinh dữ liệu tổng hợp cho test
├── tests/                                # unit test
├── docs/                                 # báo cáo, kết quả, protocol, giải thích, hình
└── configs/                              # mẫu cấu hình
```

## 8. Nguồn tham khảo

- **RailEye3D:** M. Wallner, D. Steininger, V. Widhalm, M. Schörghuber, C. Beleznai. *RGB-D Railway Platform Monitoring and Scene Understanding for Enhanced Passenger Safety.* ICPR Workshops, 2021. [doi:10.1007/978-3-030-68787-8_47](https://doi.org/10.1007/978-3-030-68787-8_47). Nhãn: https://github.com/raileye3d/raileye3d_dataset
- **danger_zone:** Roboflow Universe, "Metro Detection", CC BY 4.0.
- **YOLO11:** [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), trọng số huấn luyện trên COCO.
- **OpenCV:** Canny, Hough, các phép biến đổi màu.

Danh sách tài liệu tham khảo đầy đủ nằm trong [docs/BAO_CAO.md](docs/BAO_CAO.md). Repo không chứa ảnh RailEye3D hay trọng số mô hình.
