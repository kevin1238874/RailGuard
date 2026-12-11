# Checklist các mục còn lại trước khi nộp đồ án CS406 (RailGuard)

> **Cập nhật sau commit `d108f3a` (`protocol-v2`).**
> Các mục P0.1 (CI baseline `+0.151`), P0.2 (G5 đổi chiều `YOLO11n / 0.949 / −0.013`), P0.4 (`matplotlib` + `-e .[vision]`), P0.5 (bảng 6.1), P1.1 (`19/19` tài liệu tham khảo), P1.3 (bỏ `random erasing 0.4`) và toàn bộ `199/199` unit test đều **ĐẠT**.
>
> **QUAN TRỌNG:**
> 1. **KHÔNG cần chạy lại bất kỳ thí nghiệm hay huấn luyện nào** (G1, train `YOLO11n-seg`, G2, G3, G4, G5, ablation, detector AP). Không sửa logic thuật toán để giữ nguyên số liệu đã khoá.
> 2. **Phần còn lại phải làm bằng tay:** chụp Hình 8 (A1), xuất PDF (A1), upload Drive và dán link (A3), xoá các file checklist (A4).
> 3. **Trước khi chốt nhánh nộp bài, `git rm` cả hai file checklist nội bộ.** File này **đã được commit** ở `d108f3a`, nên chỉ xoá khỏi working tree là không đủ.

---

## Phần A — Bắt buộc trước khi nộp (P0)

### A1. Chụp Hình 8 giao diện Demo & xuất PDF đủ 8/8 hình — **CÒN LẠI**
- **Vấn đề:** `docs/BAO_CAO.md` vẫn còn comment `<!-- TODO: chèn Hình 8, ... -->` ở mục 8 (Demo). Ba hình RailEye3D (Hình 1, 3, 7) nằm trong `docs/figures/raileye3d/`, thư mục này bị git-ignore.
- **Lưu ý bản quyền:** RailEye3D dùng giấy phép **phi thương mại**, không được đưa ảnh lên link công khai (`data/README.md`). Vì vậy **chụp demo bằng ảnh danger_zone (CC BY 4.0)** và lưu vào `docs/figures/demo_ui.png` để ảnh được track trên repo. Nếu dùng frame RailEye3D thì ảnh phải nằm trong `docs/figures/raileye3d/` và sẽ không có trên GitHub.
- **Việc cần làm:**
  1. Chạy `python -m railguard demo` (mở `http://127.0.0.1:8502/`).
  2. Chọn ảnh mẫu, bấm **Phân tích**, mở cả kết quả và các bước trung gian, rồi chụp màn hình.
  3. Thay dòng `<!-- TODO ... -->` bằng `![Hình 8](figures/demo_ui.png)` kèm chú thích `*Hình 8. ...*`.
  4. **Xuất PDF từ máy có đủ `docs/figures/raileye3d/`**, rồi mở ra kiểm tra đủ **8/8 hình**.

### A2. Vá lỗi crash `FileNotFoundError` trong `railguard/g2.py` — **ĐÃ XONG**
- `learned_caches()` đọc thẳng `det_yolo11m.pkl` trước khi `run_ablation` tạo file này, nên trên máy sạch `railguard g2` / `g5-swap` sẽ crash ở `cand_c`.
- **Đã sửa:** nếu chưa có cache YOLO thì tự sinh bằng `_detect_all`, với đúng `conf/imgsz/nms_iou/device` mặc định của `run_ablation` (đọc từ chữ ký hàm, nên không bị lệch).
- **Đã kiểm chứng:** sinh lại từ thư mục trống, cache YOLO (37 frame) và hai cache `m2_learned_seg_*` **trùng khớp 100%** với cache của G2 đã chạy, nên số liệu không đổi. `pytest -q`: **199 passed**.

### A3. README: lệnh `prepare`, link dữ liệu, phương án CPU
1. **ĐÃ XONG:** thêm `--sequences red-00-00-front-left red-04-01-front-left` vào lệnh `railguard prepare` trong `README.md`. Đã chạy thử: manifest ra đúng 2 ga, 1291 dòng, giống hệt `data/processed/manifest.csv`.
2. **CÒN LẠI:** upload `danger_zone.zip` và `best.pt` lên Google Drive, rồi dán link vào `README.md` mục 3.3, `data/README.md` mục (3) và Phụ lục D `BAO_CAO.md`.
   - danger_zone là CC BY 4.0: được để chế độ "ai có link đều xem", nhưng phải ghi nguồn Roboflow "Metro Detection".
   - **Tuyệt đối không** upload ảnh RailEye3D lên link công khai.
3. **ĐÃ XONG:** thêm ghi chú `--device cpu` / đặt sẵn `best.pt` vào mục 4 `README.md` và Phụ lục D `BAO_CAO.md`.

### A4. Xoá các file checklist nội bộ khỏi nhánh nộp — **CÒN LẠI (làm cuối cùng)**
```powershell
git rm docs/CHECKLIST_SUA_DO_AN.md docs/CHECKLIST_CON_LAI.md
```
Nếu nộp link repo GitHub, hai file vẫn còn trong lịch sử commit. Thường không sao, nhưng cả nhóm nên biết.

---

## Phần B — Câu chữ trong báo cáo (P1) — **ĐÃ XONG**

- **B1.** Sửa chú thích Hình 7: chấm tròn đặc cùng màu khung là điểm chân; đường trắng mảnh là `L_safe`/`E` gán tay; hai vòng tím ở hai góc đối diện là box người vi phạm theo nhãn (đúng với `g4.py` và `pipeline.py`).
- **B2.** Thêm đoạn ngay dưới bảng Mục 4.4: Bước F dùng HSV với ngưỡng Canny/Hough mặc định cố định, không RANSAC; `phía đường ray` chỉ dùng ở F.
- **B3.** Mục 6.3: sửa chú thích Hình 5 và gạch đầu dòng "cùng hướng" (ghi rõ P làm CĐ-chọn giảm nhẹ `0.716 → 0.710`). Mục 6.4: thêm câu về CĐ-chọn (vạch mất `0.134–0.206`, detector mất `0.127–0.199`; sau P/F/R/H detector lại là nút thắt: 63/149 FN).
- **B4.** Mục 6.1: ghi mẫu số theo frame `257/273` (độ phủ 94.1%, khớp `g3.json`). Mục 6.5: thêm câu "37/37 frame Stockerau đều có người vi phạm" (đã kiểm tra trên `splits.csv`). Lời thừa nhận "P/F/R/H thiết kế có xem ảnh Fels" đã có sẵn ở mục 3 và 9.2, không cần sửa.
- **B5.** Thêm ghi chú vào `docs/labels_frozen.sha256`: hai dòng hiện có là mã của bản checkout Windows (CRLF), kèm hai mã của blob Git (LF) cho Linux/macOS (đã sửa mã LF bị gõ thiếu một ký tự trong bản checklist trước).
- **B6. Quyết định:** **giữ nguyên `docs/DECISIONS.txt`** làm nhật ký gốc, không sửa các cụm "per user" / "requested by the user". Mục "protocol chặt chẽ" trong báo cáo dựa vào file này. Khi bảo vệ, cả nhóm thống nhất giải thích rằng đây là các quyết định của nhóm, được ghi lại trước khi chạy.

---

## Phần C — Dọn dẹp nhỏ (P2)
- **ĐÃ XONG:** `docs/RESULTS.md` trỏ thêm tới bản sao `docs/DECISIONS.txt` và `docs/labels_frozen.sha256`.
- *(Bỏ)* Link `labels/lines/`: README đã có sẵn link tới `labels/lines/README.md`, và link thư mục vẫn mở được trên GitHub.
- **CÒN LẠI:** nếu nộp file `.zip`, đóng gói bằng `git archive` để tránh nén nhầm `.venv`, `outputs`, `data/` hay trọng số cục bộ.

---

## Phần D — Checklist chốt trước khi gửi bài
- [ ] Đã chụp Hình 8 (ảnh danger_zone) và xoá `<!-- TODO -->` ở mục 8 `docs/BAO_CAO.md`.
- [x] Đã sửa chú thích Hình 7 và bổ sung câu chữ ở Mục 4.4, 6.1, 6.3, 6.4, 6.5.
- [x] Đã vá `learned_caches` trong `railguard/g2.py`; `pytest -q` pass `199/199`.
- [x] Đã thêm `--sequences ...` vào lệnh `prepare` trong `README.md`.
- [ ] Đã gắn link Drive `danger_zone` + `best.pt` vào README, `data/README.md`, Phụ lục D.
- [x] Đã ghi chú CRLF/LF trong `docs/labels_frozen.sha256`.
- [ ] Đã xuất PDF từ máy có đủ ảnh và kiểm tra đủ **8/8 hình**.
- [ ] Đã `git rm docs/CHECKLIST_SUA_DO_AN.md docs/CHECKLIST_CON_LAI.md`.
