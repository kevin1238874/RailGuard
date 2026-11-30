# Ground truth vạch an toàn (L) và mép sân ga (E)

RailEye3D chỉ có nhãn `beyond_safety_line` cho từng người, không có toạ độ vạch. Thư mục này chứa
toạ độ L/E do nhóm tự gán, dùng để:

1. đo trực tiếp sai số của M2 (px, góc, IoU vùng Z) trên mọi frame;
2. chạy pipeline với vùng Z "chuẩn", tách lỗi detector khỏi lỗi dò vạch;
3. kiểm tra quy ước của nhãn `beyond_safety_line` (người gán nhãn coi chạm mép nào của vạch là vi phạm).

Mỗi sequence là một file `<sequence>.json`. File này được commit; ảnh gốc thì không.

## Chạy công cụ

```powershell
.\.venv\Scripts\python.exe -m railguard label-lines --images data --labels labels/lines
```

Trình duyệt tự mở `http://127.0.0.1:8503/`. Nhãn được tự động lưu khoảng 1 giây sau mỗi thao tác.
Mặc định công cụ đọc `data/processed/manifest.csv` (đổi bằng `--manifest`) để đánh dấu các frame có nhãn người.
Công cụ chỉ đọc hai cột `sequence` và `frame`, không đọc box hay `beyond_safety_line`.
Có thể mở thẳng một frame: `http://127.0.0.1:8503/#seq=red-04-01-front-left&frame=3330`.

## Quy ước (giữ cố định cho mọi người gán)

| Đường | Định nghĩa |
|---|---|
| `L_safe` | Mép của vạch sơn an toàn (vàng ở Fels, trắng ở Stockerau) nằm **phía sân ga**, tức phía người đứng an toàn |
| `L_track` | Mép của **cùng vạch đó** nằm phía đường ray |
| `E` | Mép ngoài cùng của mặt sân ga, nơi sân ga kết thúc và bắt đầu khe hở / hố ray |

- Dải tương phản tối nằm cạnh vạch vàng ở Fels **không** tính là vạch.
- Gán vị trí **thật** của đường, kể cả đoạn bị người che: suy từ phần còn thấy hoặc từ keyframe lân cận,
  rồi tích ô **"không chắc"** cho đường đó.
- Chỉ gán trên đoạn nhìn thấy mặt sân ga. Không kéo đường ra ngoài phần ảnh có sân ga.
- Vạch có thể hơi cong do ống kính: đặt thêm điểm ở giữa. Công cụ báo độ cong tối đa so với đường thẳng.
- Thứ tự click không quan trọng. Điểm được tự sắp xếp dọc theo đường.

## Không nhìn đáp án khi gán

- Công cụ không hiển thị box người hay nhãn `beyond_safety_line`. Đừng mở song song ảnh lỗi trong
  `outputs/*/failures/` hay kết quả auto-boundary khi đang gán.
- Gán xong **cả hai** sequence rồi mới chạy bất kỳ phép đánh giá nào dùng các nhãn này.
- Đừng sửa nhãn sau khi đã xem kết quả đánh giá. Nếu thật sự phát hiện gán sai, ghi lý do vào ô ghi chú
  của keyframe và ghi lại trong báo cáo.

## Quy trình gán

Camera gắn trên thân tàu, nên khung nhìn **xê dịch nhẹ** khi tàu rung lúc khách lên xuống. Vì vậy nhãn
được lưu theo **keyframe**; giữa hai keyframe, đường được nội suy tuyến tính.

Chỉ cần ground truth ở **các frame có nhãn người**: Fels có 273 frame, Stockerau có 37. Đó là các frame
được chấm điểm. Thanh thời gian dưới header hiện các frame này: đỏ = chưa kiểm tra, xanh = đã kiểm tra,
cam = keyframe.

1. **Dựng khung.** Ở frame có nhãn đầu tiên, nhấn `K`, chọn `1`/`2`/`3` và click để vẽ đủ ba đường.
   Nhấn `N` khoảng 10 lần (khoảng 150 frame ảnh), tạo keyframe tiếp theo và kéo điểm cho khớp.
   Lặp lại tới frame có nhãn cuối cùng. Kết quả: khoảng 20–25 keyframe cho Fels, 4–5 cho Stockerau.
2. **Kiểm tra từng frame.** Quay về frame đầu (`Shift+N` nhảy tới frame chưa kiểm tra kế tiếp). Ở mỗi
   frame, dùng kính lúp so nét đứt nội suy với mép thật:
   - khớp (lệch dưới khoảng 3 px ở ảnh gốc): nhấn `Enter`, công cụ đánh dấu xanh và nhảy sang frame kế tiếp;
   - lệch: nhấn `K` để tạo keyframe từ nội suy, kéo điểm cho khớp, rồi `Enter`.
3. Đoạn Fels 3000–3900 (đông người, tàu rung) có thể cần keyframe ở gần như mọi frame có nhãn.
4. Xong khi bộ đếm cạnh nút **✓ Đúng** đạt 273/273 (Fels) và 37/37 (Stockerau).

Sửa một keyframe làm thay đổi đoạn nội suy giữa nó và hai keyframe kề bên, nên công cụ **tự bỏ đánh
dấu** các frame đã kiểm tra trong đoạn đó (vạch lại thành đỏ). Chỉ cần nhấn `Shift+N` để kiểm tra lại.
`Ctrl+Z` hoàn tác cả thao tác sửa lẫn việc bỏ đánh dấu.

Ước tính khoảng 2–3 giờ cho cả hai sequence.

## Đo độ nhiễu của chính nhãn (nên làm)

Sau ít nhất một ngày, tự gán lại khoảng 10 frame có nhãn (chọn rải đều, có cả đoạn đông người) vào một
thư mục khác, **không** mở nhãn của lần đầu. Mỗi frame gán lại là một keyframe độc lập:

```powershell
.\.venv\Scripts\python.exe -m railguard label-lines --images data --labels labels/lines_pass2 --port 8504
```

Độ lệch giữa hai lần gán (px) là **sai số nền** của ground truth. Sai số của M2 nhỏ hơn mức này thì
không còn ý nghĩa để so sánh tiếp. Trong báo cáo, ghi rõ đây là độ lệch giữa hai lần gán của **cùng một
người** (intra-annotator), không phải giữa hai người khác nhau.

Vì người gán đã từng xem ảnh lỗi và kết quả auto-boundary trước khi gán, nhãn không hoàn toàn "mù".
Cần nêu điều này trong phần hạn chế.

## Định dạng file

```json
{
  "version": 1,
  "sequence": "red-04-01-front-left",
  "image_size": [1088, 1920],
  "coordinates": "pixels",
  "annotator": "…",
  "keyframes": [
    {"frame": 1500,
     "L_safe": [[130.0, 300.0], [20.0, 1900.0]],
     "L_track": [[150.0, 300.0], [45.0, 1900.0]],
     "E": [[480.0, 300.0], [440.0, 1900.0]],
     "uncertain": ["E"], "note": "E bị đám đông che", "updated": "2026-11-29T14:00:00+00:00"}
  ],
  "reviewed": [1515, 1530]
}
```

`reviewed` là các frame không phải keyframe mà đường nội suy đã được kiểm tra bằng mắt và chấp nhận.

Toạ độ tính theo pixel của ảnh gốc. Đọc nhãn trong code:

```python
from railguard.line_labels import load_labels
labels = load_labels("labels/lines/red-04-01-front-left.json")
labels.lines_at(3330)                         # polyline L_safe / L_track / E (đã nội suy)
labels.zone_at(3330)                          # HazardZone cho pipeline, L = L_safe
labels.zone_at(3330, safety_line="L_track")   # thử quy ước L = mép phía đường ray
```
