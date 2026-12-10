# Checklist các mục còn lại trước khi nộp đồ án CS406 (RailGuard)

> **Cập nhật sau commit `6f6bc94` (`protocol-v2`).**
> Các mục P0.1 (CI baseline `+0.151`), P0.2 (G5 đổi chiều `YOLO11n / 0.949 / −0.013`), P0.4 (`matplotlib` + `-e .[vision]`), P0.5 (bảng 6.1), P1.1 (`19/19` tài liệu tham khảo), P1.3 (bỏ `random erasing 0.4`) và toàn bộ `199/199` unit test đều **ĐẠT**.
>
> **QUAN TRỌNG:**
> 1. **KHÔNG cần chạy lại bất kỳ thí nghiệm hay huấn luyện nào** (G1, train `YOLO11n-seg`, G2, G3, G4, G5, ablation, detector AP). Tuyệt đối không sửa logic thuật toán để giữ nguyên số liệu đã khoá.
> 2. Chỉ cần chạy lại **2 việc rất nhẹ (~5 phút)**: mở `railguard demo` để chụp Hình 8, và chạy `pytest -q` sau khi vá vài dòng cache trong `railguard/g2.py`.
> 3. **Trước khi chốt nhánh nộp bài, nhớ XOÁ cả hai file checklist nội bộ** (`git rm docs/CHECKLIST_SUA_DO_AN.md` và file này) để không nộp nhầm tài liệu nháp lên repo.

---

## Phần A — Bắt buộc sửa trước khi nộp (P0)

### A1. Chụp Hình 8 giao diện Demo & xuất PDF đủ 8/8 hình
- **Vấn đề:** `docs/BAO_CAO.md` dòng `571` vẫn còn nguyên comment `<!-- TODO: chèn Hình 8, ảnh chụp giao diện demo (kết quả + các bước trung gian). -->`. Ngoài ra 3 hình RailEye3D (`Hình 1`, `Hình 3`, `Hình 7`) đang nằm trong `docs/figures/raileye3d/` (git-ignore).
- **Việc cần làm:**
  1. Chạy `python -m railguard demo` (mở `http://127.0.0.1:8502/`).
  2. Chọn 1 ảnh mẫu, bấm **Phân tích**, mở cả phần hiển thị kết quả và các bước trung gian, chụp màn hình rõ nét.
  3. Lưu ảnh vào `docs/figures/demo_ui.png` (hoặc `docs/figures/raileye3d/demo_ui.png` nếu ảnh mẫu dùng khung hình RailEye3D).
  4. Thay dòng `<!-- TODO ... -->` tại `docs/BAO_CAO.md:L571` bằng cú pháp chèn ảnh + chú thích `*Hình 8. ...*`.
  5. **Xuất file PDF báo cáo từ máy có đầy đủ `docs/figures/raileye3d/`**, mở PDF kiểm tra trực quan đủ **8/8 hình** (Hình 1 → Hình 8), không hình nào bị gãy/trống.

### A2. Vá lỗi crash `FileNotFoundError` còn sót trong `railguard/g2.py`
- **Vấn đề:** Commit `bb90261` đã thêm `if src.exists():` ở `railguard/g2.py:L84–85`, nhưng ở ứng viên `c` (`learned_seg`), `g2.py:L86–87` gọi `learned_caches(cache, ...)` **trước** `run_ablation(...)`. Bên trong `learned_caches` (`railguard/g2.py:L38`) vẫn mở thẳng `cache / f"det_{Path(d).stem}.pkl"` → nếu chạy `railguard g2` (hoặc `railguard g5-swap`) trên máy sạch chưa có `outputs/real_eval/ablation_v3` thì vẫn crash `FileNotFoundError` ở `cand_c` (và tương tự ở `g2.py:L103–105` nếu `pick == "c"`).
- **Việc cần làm:**
  - Trong `learned_caches()` (`railguard/g2.py:L38`), thay vì đọc thẳng file `.pkl` bắt buộc có sẵn, hãy tự sinh cache nếu thiếu bằng hàm `_detect_all` có sẵn trong `railguard/ablation.py` (hoặc copy fallback `det_yolo11m.pkl` từ `out / "cand_a" / "cache"` khi chạy vòng lặp `cand_c` vì `cand_a` đã tạo ngay trước đó):
    ```python
    from .ablation import _detect_all
    dets = {d: _detect_all(usable, d, cache, log=log) for d in detectors}
    ```
  - Lưu ý: đây chỉ là sửa cơ chế tạo cache khi thiếu file, **không làm thay đổi bất kỳ kết quả nào**, nên không cần chạy lại G2/G3.
  - Chạy `.\.venv\Scripts\python.exe -m pytest -q` kiểm tra vẫn pass **199/199**.

### A3. Sửa lệnh `railguard prepare` bị lỗi trong `README.md` & gắn link tải dữ liệu
- **Vấn đề:**
  1. Lệnh ở `README.md:L81`:
     ```powershell
     railguard prepare --annotations data/annotations/raileye3d_dataset --images data --out data/processed/manifest.csv
     ```
     **thiếu tham số `--sequences`**. Khi clone đủ repo nhãn RailEye3D nhưng chỉ có ảnh 2 ga, `railguard/raileye.py:L114–129` quét toàn bộ sequence trong repo nhãn và dừng ngay với `FileNotFoundError` ở `red-01-00-front-left/00090`.
  2. `README.md:L102` và `data/README.md:L40` yêu cầu tải `danger_zone.zip` / `danger_zone/` từ *"Drive của nhóm"* nhưng **chưa có bất kỳ đường link Google Drive nào**.
  3. `README.md:L56` ghi GPU là tuỳ chọn, nhưng mục 4 (`README.md:L118–119`) và `BAO_CAO.md:L698–699` ép cứng `.\.venv-gpu\Scripts\python.exe ... --device 0` mà chưa nêu phương án CPU (`--device cpu`) hoặc link tải sẵn `best.pt`.
- **Việc cần làm:**
  1. Sửa lệnh ở `README.md:L81` thành:
     ```powershell
     railguard prepare --annotations data/annotations/raileye3d_dataset --images data --sequences red-00-00-front-left red-04-01-front-left --out data/processed/manifest.csv
     ```
     *(Chạy thử nhanh 1 lệnh này trên máy có data để xác nhận manifest ra đúng 2 ga.)*
  2. Upload `danger_zone.zip` (CC BY 4.0 + CSV nhãn/split của nhóm) và `best.pt` lên Google Drive (quyền ai có link đều xem/tải được), rồi dán link trực tiếp vào `README.md` mục 3.3, `data/README.md`, và `BAO_CAO.md` Phụ lục D.
  3. Ghi chú thêm ở mục 4 `README.md` và Phụ lục D `BAO_CAO.md`: nếu không có GPU thì dùng `--device cpu` hoặc tải sẵn `best.pt` đặt vào `outputs/real_eval/seg_m2/train/weights/best.pt`.

### A4. Xoá các file checklist nội bộ khỏi nhánh nộp
- **Vấn đề:** `docs/CHECKLIST_SUA_DO_AN.md` đang bị track trên git trong thư mục `docs/` (có ghi chú nội bộ và dòng `"chưa commit"`).
- **Việc cần làm:** Sau khi xử lý xong hết các mục trong file này, chạy:
  ```powershell
  git rm docs/CHECKLIST_SUA_DO_AN.md
  ```
  và đảm bảo **không commit / không để lại** file `docs/CHECKLIST_CON_LAI.md` này trên nhánh nộp bài.

---

## Phần B — Nên sửa để tránh bị trừ điểm / hỏi vặn khi bảo vệ (P1)

### B1. Sửa chú thích Hình 7 đang viết SAI ký hiệu "chấm tím"
- **Vấn đề:** `docs/BAO_CAO.md:L557` ghi:
  > *"... khung xám nét đứt: bị R loại là bóng phản chiếu, **chấm tím: điểm chân**."*
  Nhưng trong code vẽ Hình 7 (`railguard/g4.py:L119–123`), vòng tròn tím `(255, 0, 255)` thực tế được vẽ ở **hai góc đối diện `(x1, y1)` (ngang đầu!) và `(x2, y2)` của box nhãn người vi phạm**; còn **đường trắng mảnh** là vạch `L_safe` và `E` gán tay (`g4.py:L119`); **điểm chân thật** là chấm tròn cùng màu với khung người (`railguard/pipeline.py:L288`).
- **Cách sửa (`docs/BAO_CAO.md:L557`):**
  > *Hình 7. Ví dụ đúng, sai một phần và sai hẳn trên Fels. Đỏ: DANGER, xanh lá: SAFE, xám: UNKNOWN, khung xám nét đứt: bị R loại là bóng phản chiếu, chấm tròn đặc cùng màu khung: điểm chân; đường trắng mảnh: vạch `L_safe` và `E` gán tay, hai vòng tròn tím ở hai góc đối diện: box nhãn người vi phạm.*

### B2. Ghi rõ 2 chi tiết kỹ thuật của Bước F và `track_side` trong Mục 4.4 `BAO_CAO.md`
- **Vấn đề:**
  1. Trong `railguard/final_pipeline.py:L101–111`, khối `finally: set_m2_params(**previous)` trả ngưỡng về mặc định chỉnh tay (`1.0, 16, 0.10`) trước khi gọi Bước F (`estimate_safety_line`), và `railguard/single_image.py:L86–87` cố định dùng mặt nạ **HSV** + chấm đoạn **Hough thô** (không dùng LAB, không dùng Canny ×1.4, không RANSAC).
  2. Hàm `estimate_zone()` (`final_pipeline.py:L103–104`) tự suy hướng từ ảnh và **không dùng tham số `track_side`** — chỉ Bước F (`estimate_safety_line` và `half_zone`) mới dùng `track_side`.
- **Cách sửa (chỉ bổ sung câu chữ trong `docs/BAO_CAO.md`, KHÔNG sửa code):**
  - Ở bảng Mục 4.4 (`L277`, hàng **F: chỉ dò L**) hoặc đoạn ngay dưới bảng (`L279`), thêm 1–2 câu ghi rõ:
    > *Bước F chạy độc lập khi bộ dò chính bỏ cuộc, dùng mặt nạ màu HSV và ngưỡng Hough mặc định cố định (không chạy RANSAC); tham số đầu vào `phía đường ray` được dùng cho bước F (bộ dò chính tự nhận diện hướng từ tương phản sàn ga – hố ray).*

### B3. Cân bằng kết luận RQ3 (§6.4) & Hình 5 trong `BAO_CAO.md`
- **Vấn đề:**
  - Mục 6.4 (`docs/BAO_CAO.md:L460–467`) kết luận *"Detector làm mất 0.16–0.20 F1, gấp đôi phần mất do bộ dò vạch (0.08–0.12)"* là dựa trên bảng **CĐ-tay**. Nếu tính trên chính hệ thống đề xuất **CĐ-chọn** (`0.934 / 0.728 / 0.735 / 0.601`, số đã có trong `docs/RESULTS.md` và `DECISIONS.txt:L104`), detector làm mất **`0.127–0.199`** còn bộ dò vạch làm mất **`0.134–0.206`** (ngang thậm chí nhỉnh hơn detector).
  - Chú thích Hình 5 (`docs/BAO_CAO.md:L450`) và dòng `L456` ghi các bước tác động *"như nhau / cùng hướng"*, trong khi bước **+P** làm CĐ-chọn giảm nhẹ `0.716 → 0.710` còn CĐ-tay tăng `0.749 → 0.755`.
- **Cách sửa (`docs/BAO_CAO.md`):**
  - Ở Mục 6.4 (`L467`), thêm 1 câu:
    > *Với bộ dò **CĐ-chọn** (chưa có P/F/R/H: ô GT+auto đạt `0.728`, YOLO11m+auto đạt `0.601`), phần mất do bộ dò vạch tăng lên `0.134–0.206`, ngang bằng với phần mất do detector (`0.127–0.199`) do domain shift của ngưỡng chọn trên Moscow; khi bổ sung P/F/R/H (đặc biệt là F), phần lỗi vạch giảm mạnh và detector quay lại là nút thắt lớn nhất (Bảng 7.1: 63/149 FN do detector bỏ sót).*
  - Ở `L450` và `L456`, sửa nhẹ câu *"tác dụng cùng hướng"* thành *"tổng cộng cả bốn bước P/F/R/H đều cải thiện mạnh ở cả hai bộ ngưỡng (+0.151 với CĐ-chọn và +0.135 với CĐ-tay; riêng P làm giảm nhẹ F1 trung gian ở CĐ-chọn do kéo thêm bóng phản chiếu trước khi H lọc bỏ)"*.

### B4. Ghi rõ mẫu số chỉ số theo frame & diễn đạt chặt vai trò Fels
- **Vấn đề:**
  - Mục 6.1 (`docs/BAO_CAO.md:L380`) ghi recall theo frame `0.895` nhưng chưa nêu rõ mẫu số là **257/273 frame có phán quyết** (coverage `94.1%`, đã loại `16` frame `UNKNOWN`); và ở Mục 6.5 (G5 đổi chiều), Stockerau có **37/37 frame dương tính** nên `frame F1 = 0.986` không kiểm chứng được khả năng tránh báo động sai trên frame âm.
  - `docs/DECISIONS.txt:L16–22` ghi rõ luật **H** được thiết kế sau khi xem `32/39` FP trên Fels (và tỉ số dùng cho `κ` cũng từng nhìn qua trên Fels), nên cần tránh diễn đạt quá tuyệt đối kiểu Fels chưa từng được nhìn ở bất kỳ giai đoạn nào.
- **Cách sửa:**
  - Tại `docs/BAO_CAO.md:L380`, bổ sung trong ngoặc: *"(tính trên 257/273 frame có phán quyết, độ phủ 94.1%; 16/273 frame UNKNOWN)"*.
  - Tại Mục 6.5 (`L507`), thêm ngắn gọn: *"(cả 37/37 frame Stockerau đều có người vi phạm nên chỉ số theo frame ở ga này không đo được báo động sai trên frame âm)"*.
  - Kiểm tra lại các chỗ nói *"khoá code, chấm đúng một lần"* trong `BAO_CAO.md`: giữ đúng ý **khoá cấu hình sau G2 và chấm một lần cho đánh giá chính thức v2**, đồng thời giữ nguyên lời thừa nhận trung thực ở mục hạn chế rằng luật H được thiết kế từ phân tích lỗi giai đoạn đầu trên Fels (đã có trong `DECISIONS.txt`).

### B5. Ghi chú chuẩn xuống dòng CRLF/LF trong `docs/labels_frozen.sha256`
- **Vấn đề:** Hai mã SHA-256 hiện tại trong `docs/labels_frozen.sha256` khớp với bản checkout **Windows (CRLF)**, nhưng blob lưu trong Git `HEAD` là **LF** nên máy Linux/macOS kiểm tra sẽ thấy mã khác:
  - CRLF (Windows worktree): `30ddd2bc29ad567042954b0d2b44b6d788f208255d9bbf86cf7cc318863fba44` và `3f8f6054af736a5e476169bdc3155384c786fca532823609fa61a57f083a2a1d`
  - LF (Git `HEAD` blob): `8d9746224937332d8c5c060f91862dc2941b9b39ada4a604ab8d98e5b2271c6` và `0ed47064af6dfb4ac0f76cafce138f33b30c6bfcbbf7597e71e69577164bb3a4`
- **Cách sửa:** Thêm 1 dòng ghi chú ngắn trong `docs/labels_frozen.sha256` (ví dụ `# Windows CRLF checkout` và kèm luôn 2 dòng `# Git LF blob` ở dưới) để chấm trên hệ điều hành nào cũng đối chiếu khớp.

### B6. Thống nhất xử lý các câu `"per user"` / `"requested by the user"` trong `docs/DECISIONS.txt`
- **Vấn đề:** `docs/DECISIONS.txt` có 6 dòng chứa cụm *"agreed with the user"*, *"per user"*, *"requested by the user"* (dòng `72, 93, 120, 131, 145, 149`).
- **Cách xử lý:**
  - Nếu giữ nguyên `docs/DECISIONS.txt` làm nhật ký gốc bất biến: thống nhất cả nhóm sẵn sàng giải thích minh bạch khi bảo vệ (không sửa lén rồi nhận là log gốc).
  - Hoặc không đưa file log thô vào gói nộp chính thức mà chỉ trình bày tóm tắt các mốc quyết định trung tính trong `docs/PROTOCOL_V2.md` / `BAO_CAO.md` (khi đó nhớ cập nhật lại link trỏ tới `DECISIONS.txt`).

---

## Phần C — Dọn dẹp nhỏ nếu còn thời gian (P2)
- Sửa link `labels/lines/` → `labels/lines/README.md` ở `README.md:L94` và `data/README.md:L3`.
- Cập nhật các đường dẫn `outputs/real_eval/DECISIONS.txt` và `outputs/real_eval/labels_frozen.sha256` trong `docs/RESULTS.md` (`L5, L84, L593–594`) trỏ thêm bản sao trong `docs/`.
- Nếu nộp file `.zip`, đóng gói từ `git archive` (hoặc danh sách file git track) để tránh nén nhầm `.venv`, `outputs`, `data/raw` hay trọng số cục bộ.

---

## Phần D — Checklist chốt trước khi gửi bài
- [ ] Đã chụp Hình 8 giao diện demo, xoá `<!-- TODO -->` ở `docs/BAO_CAO.md:L571`.
- [ ] Đã sửa chú thích Hình 7 (`BAO_CAO.md:L557`) và bổ sung các câu chữ ở Mục 4.4, 6.1, 6.4, 6.5.
- [ ] Đã vá lỗi `learned_caches` trong `railguard/g2.py` và chạy `pytest -q` pass `199/199`.
- [ ] Đã thêm `--sequences red-00-00-front-left red-04-01-front-left` vào `README.md:L81` và gắn link Drive `danger_zone` + `best.pt`.
- [ ] Đã cập nhật ghi chú CRLF/LF trong `docs/labels_frozen.sha256`.
- [ ] Đã `git rm docs/CHECKLIST_SUA_DO_AN.md` và xoá file checklist này khỏi nhánh nộp.
- [ ] Đã xuất PDF báo cáo từ máy có đủ ảnh và kiểm tra trực quan đủ **8/8 hình**.
