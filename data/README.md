# Dữ liệu (không commit)

Thư mục `data/` không được đưa lên GitHub (xem `.gitignore`). Mỗi thành viên tự chuẩn bị dữ liệu theo hướng dẫn dưới đây. Riêng nhãn vạch L/E do nhóm tự gán đã nằm trong repo, ở [labels/lines/](../labels/lines/).

## 1. Cấu trúc cần có

```text
data/
├── annotations/raileye3d_dataset/          # (1) nhãn RailEye3D: clone từ GitHub
│   └── anno/unified/{bboxes,params}/<sequence>/<frame>.csv
├── red-00-00-front-left/00000.png ...      # (2) ảnh Stockerau (val): 541 ảnh, khoảng 1.4 GB
├── red-04-01-front-left/00000.png ...      # (2) ảnh Fels (test): 4474 ảnh, khoảng 9.9 GB
├── danger_zone/                            # (3) danger_zone: khoảng 68 MB
│   ├── data/train/*.jpg                    #     640 ảnh 720×1280 (+ _annotations.coco.json)
│   └── nhan/
│       ├── split.json                      #     chia train/val/test theo ga
│       ├── danger_zone_L_E_coordinates.csv #     L, E suy ra từ polygon (dùng cho G1)
│       └── danger_zone_labels_by_video.csv #     polygon gốc theo video (dùng cho YOLO-seg)
├── processed/                              # (4) TỰ SINH bằng lệnh, không cần tải
│   ├── manifest.csv, splits.csv, splits_swap.csv
└── danger_zone_yolo/                       # (4) TỰ SINH bằng `railguard seg-m2 export`
```

## 2. Lấy dữ liệu

### (1) Nhãn RailEye3D

```powershell
git clone https://github.com/raileye3d/raileye3d_dataset data/annotations/raileye3d_dataset
```

### (2) Ảnh RailEye3D

Ảnh không có trong repo nhãn; nhóm đã xin ảnh từ tác giả dataset theo hướng dẫn trong README của dataset. Chỉ cần hai sequence: `red-00-00-front-left` (Stockerau) và `red-04-01-front-left` (Fels). Đặt ảnh thành `data/<sequence>/<frame>.png`; tên file là số frame 5 chữ số (`00000.png`, `00001.png`...).

> **Giấy phép phi thương mại: không đưa ảnh lên GitHub hay bất kỳ link công khai nào.** Nếu chia sẻ trong nhóm qua Google Drive, để quyền truy cập ở chế độ **Restricted** (chỉ thêm email thành viên), không bật "Anyone with the link".

### (3) danger_zone

Nguồn: Roboflow Universe "Metro Detection" (CC BY 4.0, https://universe.roboflow.com/study-jzyvf), cùng nhãn L/E và file chia theo ga do nhóm chuẩn bị. Tải thư mục `danger_zone/` từ Drive của nhóm và đặt vào `data/`, để có `data/danger_zone/data/train/` và `data/danger_zone/nhan/` như cây ở mục 1. Google Drive thường nén thư mục thành một hoặc vài file zip khi tải về; giải nén tất cả vào cùng một chỗ, và kiểm tra rằng không bị lồng thêm một cấp (`data/danger_zone/danger_zone/...`).

### (4) File tự sinh

```powershell
# manifest và tập chia theo ga (Stockerau = val, Fels = test)
railguard prepare --annotations data/annotations/raileye3d_dataset --images data --out data/processed/manifest.csv
railguard split   --manifest data/processed/manifest.csv --out data/processed/splits.csv

# tập chia đổi chiều cho G5 (val = Fels, test = Stockerau)
python -c "import pandas as pd; d=pd.read_csv('data/processed/splits.csv',dtype=str,keep_default_na=False); d['split']=d['split'].map({'val':'test','test':'val'}).fillna(d['split']); d.to_csv('data/processed/splits_swap.csv',index=False)"

# dữ liệu YOLO-seg (chỉ cần nếu train lại bộ dò vạch học được)
railguard seg-m2 export
```

`manifest.csv` lưu **đường dẫn tuyệt đối** tới ảnh, nên không chép thư mục `processed/` từ máy khác; chạy lại các lệnh trên trên máy của mình.

## 3. Kiểm tra nhanh

```powershell
python -c "from pathlib import Path as P; print(len(list(P('data/red-00-00-front-left').glob('*.png'))), len(list(P('data/red-04-01-front-left').glob('*.png'))), len(list(P('data/danger_zone/data/train').glob('*.jpg'))))"
# mong đợi: 541 4474 640
python -c "import pandas as pd; d=pd.read_csv('data/processed/splits.csv'); print(d.groupby('split').frame.nunique())"
# mong đợi: test 273, val 37 (số frame có nhãn người)
```

Sau đó có thể chạy demo (`railguard demo`) và các lệnh trong [README.md](../README.md), mục 4–6.
