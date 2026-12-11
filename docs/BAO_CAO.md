# RailGuard: Phát hiện hành khách vượt vạch an toàn sân ga từ một ảnh

> **CS406 · Xử lý ảnh và Ứng dụng** · Nhóm **Train Drivers** · GVHD: Cáp Phạm Đình Thăng
>
> | Thành viên | MSSV |
> |---|---|
> | Nguyễn Tuấn Kiệt | 24520016 |
> | Cao Hoàng Phúc | 24520026 |
> | Trần Ngọc Duy | 24520401 |
> | Vũ Văn Đạt | 24520298 |

## Tóm tắt

- **Bài toán:** từ **một ảnh RGB** của camera gắn trên thân tàu, xác định mỗi hành khách trên sân ga đang **đứng vượt vạch an toàn** (DANGER), **an toàn** (SAFE), hay **không đủ bằng chứng** (UNKNOWN).
- **Phương pháp:** pipeline 5 khối. Đóng góp chính là **bộ dò vạch bằng xử lý ảnh cổ điển** (mặt nạ màu, Canny, Hough, RANSAC, điểm tụ) cùng **bốn bước hình học** P, F, R, H xử lý người che vạch và bóng phản chiếu trên thân tàu. Người được phát hiện bằng YOLO11m có sẵn.
- **Thực nghiệm:** chia dữ liệu **theo ga**; tham số được chọn trên tập val theo quy tắc khai báo trước; code được khoá bằng mã băm rồi chấm tập test (ga Fels) **đúng một lần**.
- **Kết quả trên test:** F1 theo người **0.752** (precision 0.971, recall 0.613), hơn baseline **+0.151** (CI 95% +0.094 đến +0.204). Theo frame, hệ thống **không có báo động sai nào**.
- **Ba phát hiện chính:**
  1. **RQ1.** Bộ dò vạch học được (YOLO11n-seg train trên ga ngầm Moscow) thắng ở cả 4 ga ngầm nhưng **không dò đúng frame nào** ở ga ngoài trời; bộ dò cổ điển thắng ở cả 2 ga ngoài trời. Cách nào tốt hơn tuỳ vào ga có cùng miền với dữ liệu huấn luyện hay không.
  2. **RQ2.** Bốn bước P, F, R, H đều có đóng góp: R tăng precision, F tăng recall, H loại bóng phản chiếu khi chỉ dò được vạch an toàn.
  3. **RQ3.** Lỗi lớn nhất nằm ở **detector với người bị che**: YOLO11m gần như không bỏ sót người không bị che, nhưng chỉ bắt được 18% người bị che 75% ở ngưỡng làm việc.

### Thuật ngữ

| Ký hiệu | Nghĩa |
|---|---|
| **L** | Vạch an toàn: mép phía sân ga của dải sơn |
| **E** | Mép sân ga (nơi sân ga kết thúc, phía đường ray) |
| **Z** | Vùng nguy hiểm, nằm giữa L và E |
| **Điểm chân** | Tâm cạnh đáy box người, dùng để xét người đứng ở đâu |
| **SAFE / DANGER / UNKNOWN** | Chân ở phía an toàn của L / chân vượt L / không đủ thông tin để phán |
| **P** | Bước che người: xoá điểm cạnh nằm trong box người trước khi tìm đường thẳng |
| **F** | Bước chỉ dò L: khi không tìm được E, vẫn dò riêng L để phán |
| **R** | Bước lọc phản chiếu: loại box có chân nằm quá xa bên kia E |
| **H** | Bước ước lượng E theo chiều cao người, dùng khi chỉ có L |
| **CĐ-chọn** | Bộ dò vạch cổ điển, ngưỡng **chọn bằng dữ liệu** (dùng trong hệ thống đề xuất) |
| **CĐ-tay** | Cùng bộ dò vạch cổ điển, ngưỡng **chỉnh tay** khi viết code |
| **Học được** | Bộ dò vạch học được: YOLO11n-seg tô vùng nguy hiểm, rồi khớp L và E bằng RANSAC |
| **`success@τ`** | Tỉ lệ ảnh mà cả L và E dự đoán lệch không quá τ so với nhãn |

---

## 1. Giới thiệu

### 1.1. Bối cảnh và động lực

Trên sân ga, **vạch an toàn** là dải sơn (thường vàng hoặc trắng) chạy song song với mép sân ga. Vùng giữa vạch và mép là **vùng nguy hiểm**: khi tàu vào hoặc rời ga, người đứng ở đây có thể bị thân tàu va quệt, bị luồng gió kéo, hoặc ngã xuống đường ray. Lúc lên xuống tàu, hành khách thường chen ra sát cửa và bước qua vạch.

Hiện nay việc nhắc hành khách chủ yếu dựa vào nhân viên, loa và camera cố định trên sân ga. Sân ga dài hàng trăm mét nên khó bao quát, và mỗi ga cần hệ thống riêng. Một hướng khác là gắn camera **trên thân tàu**, nhìn dọc sân ga, như bộ dữ liệu RailEye3D [1]: chỉ cần lắp thiết bị trên tàu là giám sát được mọi ga tàu dừng.

Bài toán phù hợp với xử lý ảnh vì vạch an toàn có **màu sơn đặc trưng** và **gần thẳng** trong ảnh, đúng loại đối tượng mà tách màu, dò cạnh, biến đổi Hough, RANSAC và điểm tụ xử lý tốt. Ngược lại, gần như không có dữ liệu có nhãn vạch để huấn luyện mạng nơ-ron cho đúng góc nhìn này.

### 1.2. Phát biểu bài toán

| | |
|---|---|
| **Input** | Một ảnh RGB 1088×1920 từ camera gắn trên thân tàu đang đỗ, kèm **phía đường ray** trong ảnh (trái hay phải; là thông số lắp camera, không phải hiệu chỉnh) |
| **Output** | Với mỗi người: **SAFE**, **DANGER** hoặc **UNKNOWN**. Với mỗi frame: có hay không phải cảnh báo |
| **Đánh giá** | So với nhãn `beyond_safety_line` (vượt vạch an toàn) của RailEye3D; độ đo chính là **F1 theo người** của lớp DANGER |

**Trong phạm vi:** một ảnh; tự dò vạch an toàn và mép sân ga trên từng ảnh; nhiều người trong ảnh, kể cả người bị che hoặc bị cắt ở biên.

**Ngoài phạm vi:** theo dõi qua nhiều frame; nhận dạng hành vi khác (ngã, chen lấn); bảo đảm thời gian thực; phân biệt người đang lên xuống tàu hợp lệ.

### 1.3. Thách thức

- **Chỉ có một ảnh:** mỗi lần dừng là một ga mới; hệ thống phải phán ngay từ frame đầu, không có thời gian hiệu chỉnh, nên vạch phải được dò tự động trên từng ảnh.
- **Người bị che:** khách chen sát cửa tàu, người đứng sau bị che phần lớn cơ thể.
- **Bóng phản chiếu:** thân tàu bằng thép phản chiếu hành khách, và detector phát hiện cả các "người giả" này.
- **Vạch khó dò:** màu sơn khác nhau giữa các ga; vạch và mép sân ga bị người che thành từng đoạn ngắn; ảnh chịu phối cảnh và ánh sáng thay đổi.
- **Thiếu dữ liệu:** không có toạ độ vạch, và chỉ có ảnh của hai ga.

### 1.4. Câu hỏi nghiên cứu

Ngoài việc xây dựng hệ thống, đồ án trả lời ba câu hỏi. Mỗi thí nghiệm ở mục 6 trả lời đúng một câu.

- **RQ1.** Ở ga đích (ngoài trời, camera trên tàu), bộ dò vạch **cổ điển** hay **học được** tốt hơn, và vì sao?
- **RQ2.** Mỗi bước hình học **P, F, R, H** đóng góp bao nhiêu vào kết quả?
- **RQ3.** Lỗi còn lại nằm ở **module nào**: phát hiện người hay dò vạch?

### 1.5. Đóng góp

Đồ án không đề xuất mô hình mới. Đồ án kết hợp các kỹ thuật kinh điển với detector có sẵn, và đóng góp bốn điểm:

1. **Bộ dò vạch cổ điển cho camera trên tàu**, gồm bước P (che người) và F (chỉ dò L), xử lý trường hợp vạch bị người che.
2. **Hai bước hậu xử lý hình học R và H** chỉ dùng một ảnh, nhắm vào bóng phản chiếu trên thân tàu, một nguồn lỗi đã đo được trên dữ liệu thật.
3. **Nhãn vạch tự gán** cho 310 frame RailEye3D, cho phép đo trực tiếp bộ dò vạch và tách lỗi theo từng module.
4. **Protocol đánh giá chặt chẽ:** chia theo ga, khai báo quy tắc chọn trước khi chạy, khoá code bằng mã băm, chấm test một lần, so sánh với phương pháp học được và kiểm tra đổi chiều.

## 2. Các công trình liên quan

### 2.1. Giám sát sân ga và hiểu cảnh đường sắt

- **RailEye3D** [1] là bộ dữ liệu từ camera RGB-D gắn trên tàu, quay tại các sân ga ở Áo, có nhãn người và thuộc tính `beyond_safety_line`. Đồ án dùng nhãn này để chấm điểm, nhưng **chỉ dùng ảnh RGB**, không dùng chiều sâu.
- **RailSem19** [2] là bộ dữ liệu phân đoạn cảnh đường sắt nhìn từ buồng lái, có nhãn đường ray và hạ tầng nhưng không có vạch an toàn sân ga và không nhìn từ thân tàu. Vì sai góc nhìn và thiếu nhãn vạch, **đồ án không dùng RailSem19 trong thực nghiệm**; bộ này chỉ được khảo sát để xác định khoảng trống dữ liệu.
- Bộ dữ liệu duy nhất đồ án dùng là RailEye3D, nhưng nó cũng **không có toạ độ vạch an toàn**; vì vậy đồ án tự gán nhãn vạch trên RailEye3D (mục 3.2).

### 2.2. Dò cạnh, đường thẳng và vạch kẻ

- **Canny** [3] cho bản đồ cạnh mảnh nhờ lọc Gauss, ngưỡng kép và nối cạnh.
- **Biến đổi Hough** [4] chuyển việc tìm đường thẳng thành bỏ phiếu trong không gian tham số; OpenCV [15] hiện thực bản xác suất [5], trả về các đoạn thẳng. Ngưỡng phiếu và độ dài tối thiểu của nó là hai tham số được chọn bằng dữ liệu (mục 5.2).
- **RANSAC** [6] khớp mô hình bền vững với điểm ngoại lai; đồ án dùng nó để khớp đường thẳng từ điểm cạnh và để suy L/E từ polygon nhãn.
- **Dò vạch kẻ đường** trên ô tô [7] cũng lọc theo màu và hướng rồi khớp bằng Hough/RANSAC. Bài toán của đồ án khác ở góc nhìn (dọc sân ga từ thân tàu) và ở chỗ vạch thường bị người che.
- **Điểm tụ** [16]: các đường song song trên mặt đất hội tụ về một điểm trong ảnh; bộ dò vạch dùng ràng buộc này để chọn cặp (L, E).
- **Không gian màu HSV/LAB** [18] tách màu khỏi độ sáng, nên mặt nạ màu ít nhạy với bóng râm hơn RGB.

### 2.3. Dò vạch bằng học sâu

- Hướng học sâu coi việc dò vạch là **phân đoạn**: mạng gán nhãn từng điểm ảnh thuộc vạch, rồi khớp đường từ mask. **LaneNet** [19] là ví dụ tiêu biểu cho vạch kẻ đường, dùng phân đoạn thực thể để tách từng vạch.
- Đồ án dùng hướng này làm **phương pháp đối chứng**: fine-tune **YOLO11n-seg** [9] (mạng phát hiện kèm phân đoạn thực thể) để tô vùng nguy hiểm, rồi khớp hai cạnh của mask thành L và E bằng RANSAC. Hướng này cần ảnh có nhãn vùng, mà nguồn duy nhất có sẵn là ga tàu điện ngầm (mục 3.3).

### 2.4. Phát hiện người

- **YOLO** [8] phát hiện vật thể trong một lần chạy mạng. Đồ án dùng **YOLO11** [9] với trọng số huấn luyện sẵn trên **COCO** [10], lớp `person`, không huấn luyện lại.
- **YOLO-Pose** [11] dự đoán thêm keypoint, gồm mắt cá chân; đồ án chỉ dùng nó trong một thí nghiệm phụ (phụ lục C).
- **Hình học vật thể trong phối cảnh** [17]: với người đứng trên cùng mặt đất, chiều cao trong ảnh tỉ lệ với tỉ lệ ảnh tại vị trí đó. Đây là cơ sở của bước H.

### 2.5. Domain shift và đánh giá

- **Dataset bias** [12]: mô hình học trên một bộ dữ liệu thường giảm mạnh khi chuyển sang bộ khác. Đồ án gặp đúng hiện tượng này giữa ga ngầm và ga ngoài trời (mục 6.2).
- **Bootstrap theo khối** [13] ước lượng khoảng tin cậy khi dữ liệu tương quan theo thời gian, như các frame liền nhau trong video.

### 2.6. Vị trí của đồ án

Nhóm chưa tìm thấy công trình nào dò vạch an toàn sân ga từ camera gắn trên tàu rồi dùng kết quả đó để phán người vượt vạch. RailEye3D [1] cung cấp nhãn vi phạm nhưng không mô tả phương pháp chỉ dùng RGB. So với dò vạch kẻ đường [7, 19], khó khăn riêng của bài toán là vạch bị **chính các đối tượng cần giám sát** (hành khách) che, và thân tàu tạo ra **người giả** do phản chiếu.

## 3. Dữ liệu

### 3.1. RailEye3D: phát hiện vi phạm

- **Nguồn:** RailEye3D [1]; nhãn lấy từ repo chính thức `raileye3d/raileye3d_dataset`, ảnh do tác giả dataset cấp theo giấy phép phi thương mại (không được chia sẻ lại). Bộ dữ liệu có 10 chuỗi ảnh ở 6 ga; nhóm có ảnh của **2 chuỗi ở 2 ga**. Vì giấy phép này, repo GitHub không chứa ảnh RailEye3D; các hình có ảnh RailEye3D trong báo cáo được sinh lại bằng `scripts/make_report_figures.py` trên máy có dữ liệu.
- **Độ phân giải:** 1088×1920, camera gắn bên trái đầu tàu nhìn dọc sân ga.
- **Nhãn của dataset:** gán thủ công, cách nhau 15 frame; gồm box người, mức che khuất (0/25/50/75/100%) và thuộc tính `beyond_safety_line`.
- **Hai lớp:** người **vi phạm** (`beyond_safety_line` = True) và người **không vi phạm**.

| | Stockerau | Fels |
|---|---|---|
| Frame có nhãn | 37 | 273 |
| Số người | 252 | 1039 |
| Người vi phạm / không vi phạm | 41 (16%) / 211 | 385 (37%) / 654 |
| Frame có từ 6 người trở lên | 37/37 | 24/273 |
| Đặc điểm | Đông người nhưng đứng xa mép; nhiều người ở xa bị che khuất | Khách chen sát cửa tàu, mép sân ga thường bị che |

Phân bố mức che khuất (số người):

| Che khuất | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Stockerau, mọi người | 110 | 7 | 56 | 43 | 36 |
| Fels, mọi người | 595 | 121 | 194 | 102 | 27 |
| Fels, người vi phạm | 208 | 57 | 65 | 48 | 7 |

Dữ liệu **mất cân bằng** (16–37% vi phạm), nên đồ án không dùng accuracy làm độ đo chính (mục 5.4).

![Hình 1](figures/raileye3d/stations.jpg)

*Hình 1. Một frame của mỗi ga, với nhãn vạch tự gán (vàng: L_safe, cam: L_track, xanh: E) và nhãn người (đỏ: vi phạm, xanh lá: an toàn). Ở Stockerau người đứng xa mép; ở Fels khách chen sát cửa tàu và che mép sân ga.*

### 3.2. Nhãn vạch do nhóm tự gán

RailEye3D không có toạ độ vạch, nên nhóm tự gán bằng công cụ web `railguard label-lines`:
- Mỗi frame có ba đường: `L_safe` (mép vạch phía sân ga), `L_track` (mép vạch phía đường ray) và `E` (mép sân ga).
- Gán theo keyframe (Stockerau 3 keyframe; Fels 1 keyframe vì khung nhìn đủ ổn định), nội suy giữa các keyframe, rồi **kiểm tra bằng mắt từng frame** có nhãn người (37/37 và 273/273). Công cụ gán không hiển thị box người hay nhãn vi phạm, để người gán không bị ảnh hưởng.
- Nhãn được **chốt bằng mã băm SHA-256** trước mọi lượt đánh giá ([`labels_frozen.sha256`](labels_frozen.sha256)).
- Nhãn vạch chỉ dùng để **chọn tham số trên val** và **chẩn đoán trên test** (đo sai số bộ dò vạch, tách lỗi theo module). **Pipeline chạy thật không bao giờ dùng vạch gán tay.**

### 3.3. danger_zone: dữ liệu để chọn ngưỡng và huấn luyện bộ dò vạch

- **Nguồn:** Roboflow Universe, bộ "Metro Detection" [14], giấy phép CC BY 4.0. 640 ảnh 720×1280 cắt từ 17 video quay bằng điện thoại ở **14 ga tàu điện ngầm Moscow**.
- **Nhãn gốc:** polygon "danger-zone" (dải sàn từ mép sân ga tới vạch).
- **Ba loại ranh giới:** sơn vàng, dải sáng/trắng, dải tối; ngoài ra một ga val có ranh giới là chỗ đổi màu đá.
- Đây là bộ dữ liệu **khác miền** với RailEye3D: ga ngầm, camera cầm tay, góc nhìn thay đổi theo từng video.

![Hình 2](figures/danger_zone_examples.jpg)

*Hình 2. Ba loại ranh giới trong danger_zone với L và E suy ra từ polygon.*

### 3.4. Tiền xử lý dữ liệu

| Bước | Cách làm | Lý do |
|---|---|---|
| Suy L/E từ polygon (danger_zone) | Khớp hai cạnh dài của polygon thành hai đường thẳng bằng RANSAC | Đưa nhãn vùng về cùng dạng (L, E) với RailEye3D để chấm chung một độ đo |
| Lọc ảnh nhãn tin cậy | Giữ 449/640 ảnh được đánh dấu `reliable` trong file toạ độ L/E (L/E suy ra đáng tin cậy) | Polygon bị khoét chỗ người đứng, nên ở một số ảnh hai cạnh không suy ra được đường thẳng đúng |
| Thống nhất quy ước mép vạch | Polygon dừng ở **mép phía đường ray** của dải sơn; khi chấm trên danger_zone, bộ dò báo mép này, trên RailEye3D báo mép phía sân ga | Hai bộ dữ liệu có quy ước khác nhau |
| Xuất định dạng YOLO-seg | Polygon → file nhãn phân đoạn của Ultralytics | Để fine-tune bộ dò vạch học được |
| Ngưỡng theo tỉ lệ ảnh | Mọi ngưỡng kích thước của bộ dò vạch tính theo cạnh ngắn của ảnh | Cùng một bộ ngưỡng dùng được cho cả 720×1280 và 1088×1920 |

### 3.5. Chia dữ liệu và chống rò rỉ

**Mọi tập được chia theo ga**, nên không có frame nào của cùng một video nằm ở hai tập.

| Tập | Dữ liệu | Dùng để |
|---|---|---|
| **Train** | danger_zone: 10 ga, 336 ảnh tin cậy; COCO (trọng số YOLO có sẵn) | Dò lưới ngưỡng bộ dò vạch cổ điển; fine-tune bộ dò vạch học được |
| **Val** | danger_zone: 2 ga, 55 ảnh + **Stockerau**: 37 frame, 252 người | Chọn ngưỡng, chọn bộ dò vạch, cỡ detector, `conf`, κ, bật/tắt P/F/R/H |
| **Test** | **Fels**: 273 frame, 1039 người, chấm **một lần**; danger_zone: 2 ga, 58 ảnh (chỉ chấm bộ dò vạch) | Kết quả chính thức |

| Tham số | Học hoặc chọn ở đâu |
|---|---|
| Trọng số YOLO11m | COCO [10], dùng nguyên, không fine-tune |
| Ngưỡng bộ dò vạch CĐ-chọn | Dò lưới trên danger_zone train, chọn trên val |
| Trọng số YOLO11n-seg (đối chứng) | Fine-tune trên danger_zone train, dừng sớm theo danger_zone val |
| Chọn bộ dò vạch, cỡ detector, `conf`, κ, bật/tắt P/F/R/H | Stockerau (val) |
| Biên 0.5 × bề rộng box của R | Cố định từ trước, không quét |

**Vì sao RailEye3D không có tập train.** Hệ thống không học tham số nào trên RailEye3D. Chỉ có hai ga có ảnh; nếu dùng một ga để train thì không còn ga val hoặc test độc lập.

**Hạn chế đã biết:** các bước P/F/R/H được thiết kế từ phân tích lỗi, trong đó có xem ảnh Fels. Không tham số nào được chọn trên Fels, nhưng phần thiết kế vẫn chịu ảnh hưởng (mục 9.2).

## 4. Phương pháp

### 4.1. Tổng quan

```
                 ┌─────────────────────────────────────────────┐
 Ảnh RGB ───────►│ ① TIỀN XỬ LÝ: đổi không gian màu, Gauss,    │
 + phía đường ray│    ngưỡng thích nghi, hình thái học         │
                 └──────────────┬──────────────────────────────┘
            ┌───────────────────┴─────────────────────┐
            ▼                                         ▼
 ┌──────────────────────┐   box người   ┌──────────────────────────────┐
 │ ② PHÁT HIỆN NGƯỜI    ├──────────────►│ ③ DÒ VẠCH                    │
 │ YOLO11m (COCO)       │   (bước P)    │ a. mặt nạ màu sơn            │
 │ → box + điểm chân    │               │ b. Canny                     │
 └──────────┬───────────┘               │ c. P: xoá cạnh trong box     │
            │                           │ d. Hough   e. RANSAC         │
            │                           │ f. chọn cặp (L, E) theo      │
            │                           │    điểm tụ; thiếu E → F      │
            │                           └──────────────┬───────────────┘
            ▼                                          ▼  L, E (hoặc chỉ L)
 ┌─────────────────────────────────────────────────────────────────────┐
 │ ④ HẬU XỬ LÝ HÌNH HỌC: R loại bóng phản chiếu;                       │
 │    H ước lượng E khi chỉ có L                                       │
 └──────────────────────────────────┬──────────────────────────────────┘
                                    ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │ ⑤ PHÁN QUYẾT: SAFE / DANGER / UNKNOWN cho từng người;               │
 │    cảnh báo theo frame                                              │
 └─────────────────────────────────────────────────────────────────────┘
```

Hai nhánh dùng kết quả của nhau: bước P của nhánh vạch dùng box người; bước R và H của nhánh người dùng vạch tự dò. Vì vậy lỗi có thể lan giữa hai nhánh: khi E bị dò lệch vào trong sân ga, R loại nhầm người thật (mục 7.1).

![Hình 3](figures/raileye3d/pipeline_steps.jpg)

*Hình 3. Pipeline trên Fels frame 4065. (a) Ảnh đầu vào. (b) YOLO11m tìm 4 box (gồm 1 bóng phản chiếu trên thân tàu); bộ dò vạch tìm L (vàng) và E (xanh). (c) R loại box có chân nằm bên kia E (khung xám nét đứt); 2 người vượt vạch được phán DANGER (đỏ), người còn lại SAFE (xanh lá).*

### 4.2. Khối ①: Tiền xử lý

Hệ thống không có một bước tiền xử lý chung cho cả ảnh; mỗi nhánh có tiền xử lý gắn với mục đích riêng:

| Nhánh | Các bước | Mục đích |
|---|---|---|
| Dò vạch: kích thước | Ảnh có cạnh ngắn lớn hơn 720 px được thu nhỏ (nội suy `INTER_AREA`) về cạnh ngắn 600 px; vạch tìm được được đổi lại toạ độ ảnh gốc. RailEye3D (1088×1920) được thu nhỏ, danger_zone (720×1280) giữ nguyên | Giảm thời gian chạy và nhiễu hạt; mọi ngưỡng tính theo cạnh ngắn nên không phụ thuộc độ phân giải |
| Dò vạch: mặt nạ màu | BGR → HSV hoặc LAB [18]. Màu vàng: ngưỡng cố định. Màu trắng: **ngưỡng thích nghi theo từng ảnh**, lấy phân vị 90 của kênh độ sáng. Khi vùng "vàng" chiếm hơn 23% ảnh (thường là nền đá màu ấm), siết ngưỡng để chỉ giữ dải sơn đậm | Tách màu sơn khỏi độ sáng; tự bù độ phơi sáng khác nhau giữa các ảnh |
| | Phép mở 3×3, rồi phép đóng 5×5 | Xoá đốm nhiễu, nối các đoạn sơn bị đứt |
| Dò vạch: nhánh cạnh | Ảnh xám, lọc Gauss 5×5 | Giảm nhiễu hạt trước Canny |
| Phát hiện người | Tiền xử lý mặc định của Ultralytics: letterbox về 1280, chuẩn hoá về [0, 1] | Giống lúc YOLO được huấn luyện |

Tiền xử lý toàn ảnh (CLAHE, hiệu chỉnh gamma) đã được thử trên val nhưng không cải thiện F1, nên hệ thống đưa **ảnh gốc** vào cả hai nhánh (phụ lục B).

### 4.3. Khối ②: Phát hiện người

- **Detector:** YOLO11m [9], trọng số COCO [10], lớp `person`; `conf` 0.50, imgsz 1280, NMS IoU 0.7. Cỡ YOLO11m được chọn trong 5 cỡ YOLO11 trên val (mục 5.2).
- **Không fine-tune:** RailEye3D chỉ có ảnh hai ga và cả hai đã dùng làm val và test, nên không còn dữ liệu cùng miền để huấn luyện.
- **Điểm chân:** tâm cạnh đáy của box.

### 4.4. Khối ③: Dò vạch (đóng góp chính)

Bộ dò vạch tìm hai đường L và E trên từng ảnh qua 6 bước:

| Bước | Làm gì | Vì sao |
|---|---|---|
| **a. Mặt nạ màu** | Tách vùng sơn vàng/trắng từ ảnh LAB (khối ①). Nếu không tìm được đường nào từ vệt sơn, chạy lại toàn bộ bước a–f với mặt nạ **dải tối hẹp** (dải ít màu, tối hơn nền sân ga ở cả hai bên) | Vạch an toàn khác nền ở màu sơn; một số ga dùng dải tối thay cho sơn |
| **b. Canny** [3] | Lấy cạnh trên mặt nạ màu và trên ảnh xám; ngưỡng Canny nhân với hệ số chọn bằng dữ liệu (×1.4) | Mép vạch và mép sân ga là các cạnh dài |
| **c. P: che người** | Tạo mask từ box người, co vào một biên 1.4% cạnh ngắn ảnh, xoá điểm cạnh bên trong | Viền người đứng sát mép bị nhầm thành vạch; co mask để không xoá nhầm mép sân ga ngay dưới chân người |
| **d. Hough** [5] | Tìm đoạn thẳng; ngưỡng phiếu = cạnh ngắn/12, độ dài tối thiểu = 0.13 × cạnh ngắn | Gom điểm cạnh thành đoạn thẳng |
| **e. RANSAC** [6] | Khớp các đoạn thành đường ứng viên, bền vững với điểm ngoại lai | Vạch bị người che thành nhiều đoạn rời |
| **f. Chọn cặp (L, E)** | Chấm điểm từng cặp: L phải có vệt sơn hẹp, đều, phía an toàn là nền sân ga; E phải là chỗ sàn sáng chuyển sang hố ray tối; L và E phải hội tụ về **cùng điểm tụ** [16]. Không cặp nào đủ tin cậy thì **bỏ cuộc** | Loại đường giả: gạch lát, bóng phản chiếu, viền vạch sơn |
| **F: chỉ dò L** | Khi không tìm được E, tìm riêng L (có sơn phía đường ray, không có sơn phía sân ga), thay E bằng biên ảnh | Ở frame đông người, mép sân ga bị che hoàn toàn nhưng vạch sơn vẫn thấy một phần |

Bước F chạy độc lập khi bộ dò chính bỏ cuộc: dùng mặt nạ màu HSV với ngưỡng Canny/Hough mặc định cố định (không dùng ngưỡng chọn bằng dữ liệu, không chạy RANSAC). Tham số đầu vào *phía đường ray* chỉ được dùng ở bước F; bộ dò chính tự nhận ra hướng từ tương phản giữa sàn ga và hố ray.

Bộ dò có 7 biến thể (HSV hoặc LAB × cách gom đoạn: Hough trực tiếp, phân cụm, RANSAC, và một biến thể dùng thêm bằng chứng vùng). Biến thể và ngưỡng được chọn bằng dữ liệu (mục 5.2); hệ thống đề xuất dùng `lab_hough_ransac`.

### 4.5. Khối ④: Hậu xử lý hình học

| Bước | Cách làm | Cơ sở |
|---|---|---|
| **R** (lọc phản chiếu) | Loại box có điểm chân nằm bên kia E quá **0.5 × bề rộng box** | Bóng phản chiếu trên thân tàu luôn "đứng" ở phía đường ray, ngoài mép sân ga; người thật thì không |
| **H** (E theo chiều cao) | Khi chỉ có L (bước F), ước lượng E tại chân mỗi người: E = L + κ × chiều cao box, với **κ = 0.507**; sau đó áp R | Theo phối cảnh [17], khoảng cách L→E trong ảnh tỉ lệ với chiều cao người đứng cùng chỗ. κ là trung vị tỉ số này trên 252 người của val, ổn định hơn nhiều so với tỉ số theo bề rộng box |

### 4.6. Khối ⑤: Phán quyết

| Vị trí điểm chân | Kết quả |
|---|---|
| Phía an toàn của L | **SAFE** |
| Giữa L và E, hoặc vượt E | **DANGER** |
| Frame không có vạch, hoặc chân ngoài vùng quan sát | **UNKNOWN** |

Hệ thống **không bao giờ mặc định SAFE** khi thiếu thông tin. Frame cần cảnh báo nếu có ít nhất một người DANGER.

### 4.7. Baseline và phương pháp đối chứng

| | Khối ② | Khối ③ | P/F/R/H |
|---|---|---|---|
| **Baseline** | YOLO11m | Bộ dò vạch cổ điển (bước a, b, d, e, f) | Không |
| **Đối chứng** | YOLO11m | **Bộ dò học được:** YOLO11n-seg tô vùng nguy hiểm, khớp hai cạnh mask thành L, E bằng RANSAC; không có vùng thì dùng F | Có |
| **Đề xuất** | YOLO11m | Bộ dò cổ điển CĐ-chọn | Có |

Baseline và đề xuất dùng **cùng detector và cùng bộ dò vạch**, nên chênh lệch giữa hai hệ thống chỉ đến từ P, F, R, H. Đối chứng chỉ thay khối ③, nên chênh lệch với đề xuất chỉ đến từ cách dò vạch.

## 5. Thiết lập thực nghiệm

### 5.1. Protocol

```
danger_zone train ──► dò lưới 63 bộ ngưỡng, giữ top 5 ─┐
                  ──► fine-tune YOLO11n-seg ───────────┼──► val: chọn 1 trong 3 bộ dò vạch,
                                                       │    chọn conf, κ, bật/tắt P/F/R/H
ngưỡng chỉnh tay (CĐ-tay) ─────────────────────────────┘                │
                                                                        ▼
                                         ghi mã băm code ──► chấm Fels MỘT lần
                                                                        │
                                         phân tích lỗi (không đổi phương pháp), đổi chiều
```

- Mọi quy tắc chọn được **ghi kèm thời điểm trước khi chạy** trong nhật ký quyết định [`DECISIONS.txt`](DECISIONS.txt).
- Sau khi chấm Fels, **không tham số nào được đổi lại** theo kết quả test. Các thí nghiệm sau đó chỉ để phân tích.

### 5.2. Các phương án và cách chọn

| | Dò vạch | Phát hiện người |
|---|---|---|
| Phương án | 7 biến thể × 3 hệ số Canny {0.7, 1.0, 1.4} × 3 mức Hough {lỏng, mặc định, chặt} = 63 bộ ngưỡng; ngưỡng chỉnh tay; bộ dò học được | 5 cỡ YOLO11 (n/s/m/l/x); `conf` 0.10–0.80 × imgsz 640/1280 |
| Vòng 1 (train) | Giữ 5 bộ ngưỡng có `success@τ` cao nhất trên danger_zone train | — |
| Vòng 2 (val) | Trong top 5, chọn bộ có trung bình `success@τ` trên danger_zone val và Stockerau cao nhất → **CĐ-chọn** | `conf` 0.50, imgsz 1280, chọn theo F1 trên Stockerau ở giai đoạn đầu (phụ lục A.3) |
| Vòng 3 (val) | So 3 ứng viên CĐ-chọn, CĐ-tay, Học được theo **F1 phát hiện vi phạm** trên Stockerau; hoà thì ưu tiên ứng viên được chọn trên nhiều dữ liệu hơn | — |
| Cuối (val) | Sau khi chọn cỡ detector, bật/tắt lần lượt R, F, P, H: giữ nếu F1 trên val không giảm | Cỡ detector: F1 trên Stockerau **với vạch gán tay** (chỉ đo detector); hoà thì lấy cỡ nhỏ hơn → **YOLO11m** (0.963, hoà YOLO11x) |

### 5.3. Tham số

| Thành phần | Giá trị |
|---|---|
| Bộ dò vạch (CĐ-chọn) | `lab_hough_ransac`; ngưỡng Canny ×1.4; Hough: ngưỡng phiếu = cạnh ngắn/12, độ dài tối thiểu 0.13 × cạnh ngắn |
| Bộ dò vạch (CĐ-tay) | `hsv_canny_hough`; Canny 65/145 (ảnh xám), 35/110 (mặt nạ); Hough: cạnh ngắn/16, 0.10 × cạnh ngắn |
| Detector | YOLO11m, `conf` 0.50, imgsz 1280, NMS IoU 0.7 |
| R / H | Biên 0.5 × bề rộng box / κ = 0.507 |
| YOLO11n-seg (đối chứng) | Khởi tạo từ `yolo11n-seg.pt` (COCO); tối đa 100 epoch, dừng sớm (patience 30) ở epoch 72, tốt nhất ở epoch 42; imgsz 640, batch 16. Optimizer AdamW (chọn tự động bởi Ultralytics), lr 0.002, momentum 0.9, weight decay 5e-4, warmup 3 epoch, lr giảm tuyến tính về 1%. Loss: CIoU + DFL cho box, BCE cho mask và lớp. Augmentation: mosaic (tắt 10 epoch cuối), lật ngang 0.5, HSV (0.015/0.7/0.4), tịnh tiến 0.1, scale 0.5. Suy luận với `conf` 0.25 |

### 5.4. Độ đo

| Độ đo | Cách tính | Vì sao chọn |
|---|---|---|
| **F1 theo người** (chính) | Ghép box dự đoán với box nhãn một-một theo IoU ≥ 0.5. **TP:** người vi phạm bị phán DANGER. **FN:** người vi phạm bị phán SAFE hoặc UNKNOWN, bị detector bỏ sót, hoặc ở frame không có vạch. **FP:** người an toàn hoặc box thừa bị phán DANGER | Dữ liệu mất cân bằng; precision cho biết hệ thống có báo động sai không, recall cho biết có bỏ lọt người nguy hiểm không |
| Confusion matrix | Nhãn (vi phạm / an toàn / box thừa) × kết quả (DANGER / SAFE / UNKNOWN / detector bỏ sót / bị R, H loại) | Cho thấy mỗi người "rơi" ở khối nào của pipeline |
| F1 theo frame | "Frame này có cần cảnh báo không?"; frame UNKNOWN không tính | Gần cách dùng thực tế |
| **AP@0.5**, AP@[.5:.95] | Diện tích dưới đường precision–recall của detector, nội suy 101 điểm như COCO [10] | Đo riêng chất lượng detector, không phụ thuộc ngưỡng `conf` |
| `success@τ`, IoU vùng | Lấy 50 điểm trên vạch nhãn, đo khoảng cách tới vạch dự đoán; thành công nếu cả L và E lệch tối đa ≤ τ = 2.5% bề rộng ảnh (27.2 px trên RailEye3D). Bỏ cuộc tính là thất bại | Đo trực tiếp bộ dò vạch; τ theo tỉ lệ ảnh để so được hai bộ dữ liệu |
| Khoảng tin cậy 95% | Bootstrap theo khối [13] 10 frame liên tiếp, 2000 lần, so sánh cặp trên cùng frame | Các frame liền nhau trong video có tương quan |

### 5.5. Môi trường

Windows 11, Intel Core i7-12650H, Python 3.11.7, PyTorch 2.15 (CPU), ultralytics 8.4.215, OpenCV 4.14.0. Mọi số liệu trên RailEye3D chạy trên CPU. Riêng YOLO11n-seg được train trên GPU RTX 4050 (17 phút).

## 6. Kết quả và thảo luận

### 6.1. Kết quả chính trên Fels

| Phương pháp | Precision | Recall | **F1** | TP / FP / FN |
|---|---|---|---|---|
| Baseline: YOLO11m + CĐ-chọn | 0.743 | 0.504 | 0.601 | 194 / 67 / 191 |
| Đối chứng: YOLO11m + Học được + P/F/R/H | 0.980 | 0.626 | 0.764 | 241 / 5 / 144 |
| ↳ cùng đối chứng, **không có F** | 1.000 | 0.003 | 0.005 | 1 / 0 / 384 |
| **Đề xuất: YOLO11m + CĐ-chọn + P/F/R/H** | **0.971** | **0.613** | **0.752** | 236 / 7 / 149 |
| *Trần: box người đúng + vạch gán tay* | *1.000* | *0.875* | *0.934* | *337 / 0 / 48* |

| So sánh | Chênh F1 | Khoảng tin cậy 95% |
|---|---|---|
| Đề xuất − Baseline | **+0.151** | +0.094 đến +0.204 |
| Đối chứng − Đề xuất | +0.012 | −0.023 đến +0.044 |

- **Hệ thống đề xuất hơn baseline +0.151 F1**, khoảng tin cậy không chứa 0. Vì hai hệ thống chỉ khác nhau ở P/F/R/H, toàn bộ mức tăng đến từ bốn bước này (mục 6.3).
- **Đối chứng nhỉnh hơn đề xuất 0.012, nhưng chênh lệch không có ý nghĩa thống kê** (khoảng tin cậy chứa 0). Quan trọng hơn, con số 0.764 **không phải của mạng học được**: YOLO11n-seg chỉ tìm ra vùng nguy hiểm ở **8/273 frame**, 265 frame còn lại đi qua bước F của bộ dò cổ điển. Khi tắt F, đối chứng chỉ còn F1 0.005. Hệ thống đề xuất được chọn trên val theo quy tắc khai báo trước, không chọn lại theo test.
- **Theo frame:** precision 1.000, recall 0.895, F1 0.945, tính trên 257/273 frame có phán quyết (độ phủ 94.1%; 16/273 frame UNKNOWN). **Không có frame nào báo động sai.**
- **Trần 0.934:** ngay cả với box người và vạch hoàn hảo, 48 người vi phạm vẫn bị phán SAFE. Họ đứng ngay trên vạch, và nhãn tính họ là vi phạm; đây là quy ước của nhãn chứ không phải lỗi phương pháp.

![Hình 4](figures/confusion_matrix.png)

*Hình 4. Confusion matrix của hệ thống đề xuất trên Fels. Mỗi người có nhãn được xếp vào đúng một cột theo chỗ họ "rơi" khỏi pipeline; hàng thứ ba là box YOLO không khớp người nào (phần lớn là bóng phản chiếu). Màu là tỉ lệ trong hàng.*

Confusion matrix cho thấy:
- **Gần như không báo nhầm:** chỉ 1/654 người an toàn bị phán DANGER; 6/7 FP là box thừa.
- **Lỗi nằm ở recall và phân tán ở nhiều khối:** trong 149 người vi phạm bị bỏ lỡ, 63 do detector bỏ sót, 42 bị phán SAFE (đứng sát vạch), 25 bị R loại nhầm, 19 bị phán UNKNOWN (18 ở frame không có vạch, 1 có chân nằm ngoài ảnh).
- **R/H vừa lợi vừa hại:** loại được 69/125 box thừa (55%), nhưng loại nhầm 40 người thật (25 vi phạm, 15 an toàn); cả 40 đều do R, H không loại nhầm ai.

### 6.2. RQ1: Bộ dò vạch cổ điển hay học được?

**Bước 1: chọn ngưỡng bộ dò cổ điển trên danger_zone.**

| Bộ ngưỡng | Train | Moscow val | Stockerau | Điểm val |
|---|---|---|---|---|
| **`lab_hough_ransac`, Canny ×1.4, Hough chặt (CĐ-chọn)** | 0.345 | 0.382 | 0.811 | **0.596** |
| `hsv_hough_ransac`, Canny ×1.4, Hough mặc định | 0.351 | 0.327 | 0.865 | 0.596 |
| *CĐ-tay (hạng 39/63 trên train, không vào top 5)* | *0.286* | *0.291* | *0.946* | *(0.618)* |

*Số là `success@τ`; điểm val là trung bình của Moscow val và Stockerau.*

- **Trên Moscow, mọi bộ ngưỡng cổ điển đều yếu** (tốt nhất 35%): bộ dò tìm vạch theo màu sơn, nên gần như không làm được với ranh giới là dải tối.
- **CĐ-tay bị loại ngay ở vòng train**, dù nếu được xét ở val thì điểm của nó (0.618) cao hơn CĐ-chọn, chủ yếu nhờ Stockerau. Nghĩa là chính bước lọc trên dữ liệu ga ngầm đã loại bộ ngưỡng hợp với ga ngoài trời.

**Bước 2: so ba bộ dò vạch theo từng ga.**

| Bộ dữ liệu | Ga | Loại ranh giới | Số ảnh | CĐ-chọn | CĐ-tay | Học được |
|---|---|---|---|---|---|---|
| danger_zone val | Kievskaya | đổi màu đá | 28 | 0.321 | 0.214 | **0.357** |
| danger_zone val | Sretensky boulevard | sơn vàng | 27 | 0.444 | 0.370 | **1.000** |
| danger_zone test | Avtozavodskaya | sơn vàng | 25 | 0.000 | 0.000 | **1.000** |
| danger_zone test | Teatralnaya | dải sáng/tối | 33 | 0.000 | 0.000 | **0.697** |
| RailEye3D val | Stockerau | sơn trắng | 37 | 0.811 | **0.946** | 0.000 |
| RailEye3D test | Fels | sơn vàng | 273 | 0.487 | **0.601** | 0.000 |

*Số là `success@τ`. Ga train của danger_zone không có trong bảng vì bộ dò học được đã train trên đó (train 0.988).*

**Bước 3: chọn bộ dò cho pipeline trên Stockerau (val).**

| Ứng viên | F1 Stockerau | TP / FP / FN |
|---|---|---|
| **CĐ-chọn** | **0.963** | 39 / 1 / 2 |
| CĐ-tay | 0.963 | 39 / 1 / 2 |
| Học được | 0.950 | 38 / 1 / 3 |

CĐ-chọn và CĐ-tay hoà, nên chọn CĐ-chọn theo quy tắc đã khai báo. Stockerau quá dễ để phân biệt hai bộ ngưỡng.

**Trả lời RQ1:**
- **Không có cách nào tốt nhất ở mọi ga.** Ở ga ngầm (cùng miền với dữ liệu train), bộ dò học được thắng ở cả 4 ga, kể cả 2 ga test chưa dùng để chọn gì (1.000 và 0.697), trong khi bộ dò cổ điển gần như không dò đúng ảnh nào. Ở ga ngoài trời, **bộ dò học được không dò đúng frame nào** (0/37, 0/273), còn bộ dò cổ điển dò đúng 49–95%.
- **Vì sao bộ dò học được thất bại ở ga ngoài trời:** nó chỉ thấy ga ngầm và camera cầm tay. Với camera gắn trên thân tàu, mask của nó có độ tin cậy chỉ 0.10–0.31 và rơi vào khe tối giữa mép sân ga và thân tàu. Bước chuyển từ mask sang vạch đã được kiểm tra riêng (mask đúng → vạch đúng 99–100%), nên đây là **domain shift của mạng** [12].
- **Vì sao bộ dò cổ điển thất bại ở ga ngầm:** ranh giới có khi là dải tối hoặc chỗ đổi màu đá, không phải sơn; video cầm tay làm góc nhìn thay đổi liên tục.
- **Kết luận:** cách nào tốt hơn phụ thuộc vào việc ga đích có **cùng miền** với dữ liệu dùng để train hoặc chọn tham số hay không. Vì dữ liệu có nhãn vùng duy nhất (Moscow) khác miền với ga đích, hệ thống dùng bộ dò cổ điển. Ngay cả ngưỡng của bộ dò cổ điển cũng chịu domain shift: ngưỡng chọn trên Moscow kém hơn ngưỡng chỉnh tay ở cả hai ga ngoài trời (mục 7.2).

### 6.3. RQ2: Mỗi bước P, F, R, H đóng góp bao nhiêu?

| Cấu hình (Fels) | F1 CĐ-chọn | FP | F1 CĐ-tay | FP |
|---|---|---|---|---|
| Baseline: YOLO11m + bộ dò vạch | 0.601 | 67 | 0.653 | 63 |
| + R | 0.621 | 8 | 0.705 | 8 |
| + R + F | 0.716 | 26 | 0.749 | 19 |
| + R + F + P | 0.710 | 44 | 0.755 | 39 |
| **+ R + F + P + H (đề xuất)** | **0.752** | **7** | 0.788 | 10 |

*Cột CĐ-tay chỉ để đối chiếu: ngưỡng chỉnh tay được đặt khi đã xem Fels, nên số của nó lạc quan.*

![Hình 5](figures/ablation_f1.png)

*Hình 5. F1 trên Fels khi thêm lần lượt từng bước, với hai bộ ngưỡng. Hai chuỗi gần như song song: tổng cộng P/F/R/H cải thiện mạnh với cả hai bộ ngưỡng; khoảng cách giữa hai chuỗi đến từ bộ dò vạch.*

- **R tăng precision mạnh nhất:** FP giảm 67 → 8. Phần lớn báo động sai của baseline là bóng phản chiếu trên thân tàu. Với vạch gán tay, R giảm FP 80 → 9 mà không mất người vi phạm nào.
- **F tăng recall mạnh nhất:** số frame không có vạch giảm từ 40 xuống 8; F1 +0.095.
- **P chỉ có lợi khi đi cùng F.** Dùng một mình, P làm hại vì xoá luôn bằng chứng của mép sân ga. Đi cùng F, P giúp bộ dò L tìm được vạch ở nhiều frame hơn (frame không có vạch còn 4), nhưng kéo theo bóng phản chiếu trong các frame chỉ có L, nên FP tăng.
- **H xử lý đúng phần FP đó:** trong frame chỉ có L, R không hoạt động (E là biên ảnh); H ước lượng E theo chiều cao người nên loại được bóng phản chiếu, đưa FP từ 44 về 7 mà không mất TP nào. Kết quả gần như không đổi khi κ thay đổi trong khoảng 0.40–0.60.
- **Tổng cộng cả bốn bước cải thiện mạnh với hai bộ ngưỡng:** +0.151 (CĐ-chọn) và +0.135 (CĐ-tay). Riêng P làm F1 trung gian của CĐ-chọn giảm nhẹ (0.716 → 0.710) vì kéo thêm bóng phản chiếu, phần này được H lọc bỏ ở bước sau.

### 6.4. RQ3: Lỗi nằm ở module nào?

**Tách lỗi bằng bảng 2×2** (Fels, bộ dò CĐ-tay, chưa có P/F/R/H). Thay detector bằng box nhãn, hoặc thay vạch tự dò bằng vạch gán tay, để đo riêng phần mất của từng module:

| | Vạch gán tay | Vạch tự dò |
|---|---|---|
| **Box người đúng** | 0.934 | 0.817 |
| **YOLO11m** | 0.735 | 0.653 |

- **Detector làm mất 0.16–0.20 F1**, gấp đôi phần mất do bộ dò vạch (0.08–0.12).
- **Với bộ dò CĐ-chọn** (chưa có P/F/R/H: box đúng + vạch tự dò 0.728, YOLO11m + vạch tự dò 0.601), phần mất do bộ dò vạch tăng lên 0.134–0.206, ngang với phần mất do detector (0.127–0.199), do ngưỡng chọn trên Moscow chịu domain shift. Khi thêm P/F/R/H (nhất là F), lỗi vạch giảm mạnh và detector trở lại là nút thắt lớn nhất: 63/149 người vi phạm bị bỏ lỡ là do detector bỏ sót (mục 6.1).

**Chất lượng riêng của detector:**

| Ga | Số người | AP@0.5 | AP@[.5:.95] | P / R tại `conf` 0.50 |
|---|---|---|---|---|
| Stockerau (val) | 252 | 0.681 | 0.496 | 0.918 / 0.536 |
| Fels (test) | 1039 | **0.890** | 0.680 | 0.875 / 0.842 |

| Che khuất (Fels) | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Số người | 595 | 121 | 194 | 102 | 27 |
| Recall tại `conf` 0.50 | 0.998 | 0.992 | 0.737 | **0.176** | 0.000 |
| Recall tại `conf` 0.001 | 1.000 | 1.000 | 0.969 | 0.696 | 0.259 |

![Hình 6](figures/detector_pr.png)

*Hình 6. Đường precision–recall của YOLO11m trên hai ga; chấm tròn là điểm làm việc của hệ thống (`conf` 0.50).*

- **Người không bị che thì YOLO11m gần như không bỏ sót** (recall 0.998). Toàn bộ phần bỏ sót nằm ở người bị che từ 50% trở lên.
- **Phần lớn người bị che 50–75% vẫn có box, nhưng độ tin cậy dưới 0.50.** Hạ ngưỡng sẽ bắt được họ, nhưng precision rơi mạnh (Hình 6), vì bóng phản chiếu cũng nằm ở vùng độ tin cậy thấp. Hướng cải thiện vì vậy là phân biệt người thật bị che với bóng phản chiếu, không phải đổi detector.
- **Stockerau có AP thấp hơn** vì 79/252 người ở đây bị che từ 75% trở lên (đứng sau người khác, ở xa). Phần lớn họ không vi phạm, nên F1 phát hiện vi phạm trên Stockerau vẫn cao (0.963).
- **AP bị đánh giá thấp:** RailEye3D không gán nhãn bóng phản chiếu, nên chúng bị tính là FP.

**Trả lời RQ3:** nút thắt lớn nhất là **detector với người bị che**, tiếp theo là bộ dò vạch ở frame đông người (mục 7.2).

### 6.5. Khả năng tổng quát hoá

**Đổi chiều (val Fels, test Stockerau).** Lặp lại toàn bộ các bước chọn trên val với hai ga đổi vai trò, đúng các quy tắc đã khai báo trước (kể cả bước chọn cỡ detector):

| | Chiều chính | Đổi chiều |
|---|---|---|
| Val / test | Stockerau / Fels | Fels / Stockerau |
| Ngưỡng chọn bằng dữ liệu (chọn lại trên Moscow val + ga val) | `lab_hough_ransac` ×1.4, Hough chặt | `hsv_canny_hough` ×1.4, Hough chặt |
| F1 trên val: ngưỡng chọn bằng dữ liệu / CĐ-tay / Học được | 0.963 / 0.963 / 0.950 | 0.776 / **0.788** / 0.764 |
| Bộ dò được chọn | Ngưỡng chọn bằng dữ liệu (= CĐ-chọn, do hoà) | **CĐ-tay** |
| Cỡ detector được chọn (F1 val với vạch gán tay) | YOLO11m (0.963, hoà YOLO11x) | **YOLO11n** (0.743; YOLO11m 0.735) |
| F1 trên test | 0.752 | 0.949 |
| So với baseline trên test (CI 95%) | +0.151 (+0.094 đến +0.204) | −0.013 (−0.039 đến 0.000) |

- **Khi val là ga khó và đông người, quy trình tự chọn ra ngưỡng hợp với ga ngoài trời.** Điều này xác nhận kết luận ở RQ1: muốn chọn đúng cho một loại ga, cần val **cùng loại ga và đủ khó**.
- **Cỡ detector không ổn định giữa hai chiều:** trên cả hai ga val, các cỡ YOLO11 chênh nhau dưới 0.03 F1, nên lựa chọn cỡ detector không có bằng chứng mạnh.
- **Stockerau quá dễ để làm test:** baseline đã đạt 0.962. Cả 37/37 frame Stockerau đều có người vi phạm, nên chỉ số theo frame ở ga này không đo được báo động sai trên frame âm. Mức −0.013 là đúng một người vi phạm (bước P làm mất người này khi đi cùng YOLO11n; với YOLO11m, cấu hình đầy đủ và baseline cùng đạt 0.963), và khoảng tin cậy chạm 0. Chiều này không kiểm chứng được lợi ích của P/F/R/H, chỉ cho thấy chúng không gây hại đáng kể trên ga dễ.

**Ga mới chưa từng dùng.** Hai ga test của danger_zone chưa được dùng để chọn gì: bộ dò cổ điển dò đúng 0/58 ảnh, bộ dò học được 48/58 (mục 6.2). Kết quả này cho thấy giới hạn của từng cách khi chuyển miền, theo hai chiều ngược nhau.

### 6.6. Tóm tắt

- **RQ1:** bộ dò học được thắng trong cùng miền nhưng thất bại hoàn toàn khi chuyển từ ga ngầm sang ga ngoài trời; bộ dò cổ điển là lựa chọn đúng cho ga đích khi không có dữ liệu cùng miền.
- **RQ2:** R, F, H đều có đóng góp rõ; P chỉ có lợi khi đi cùng F; bốn bước cùng nhau tăng +0.151 F1.
- **RQ3:** detector với người bị che là nguồn lỗi lớn nhất, gấp đôi bộ dò vạch.

## 7. Phân tích lỗi

### 7.1. Lỗi theo nguyên nhân

| Bỏ sót (FN = 149) | Số người | Báo động sai (FP = 7) | Số người |
|---|---|---|---|
| Detector bỏ sót (người bị che) | 63 | Box thừa, frame có E | 3 |
| Phán SAFE (đứng sát vạch hoặc vạch lệch) | 42 | Box thừa, frame chỉ có L | 3 |
| **R loại nhầm người thật (E dò sai)** | **25** | Người an toàn bị phán DANGER | 1 |
| Frame không có vạch | 18 | | |
| Chân nằm ngoài ảnh | 1 | | |

- **Detector bỏ sót người bị che** là nguồn lỗi lớn nhất, tiếp theo là người đứng sát vạch.
- **R loại nhầm người thật** khi bộ dò đặt E lệch vào trong sân ga, thường do người quỳ hoặc cúi sát cửa tàu che mép thật. Khi đó chân người thật nằm "bên kia E" nên bị coi là bóng phản chiếu. Đây là cái giá của R: khi E đúng, R chỉ loại bóng; khi E sai, R khuếch đại lỗi của bộ dò vạch. H không loại nhầm người nào.

### 7.2. Lỗi của bộ dò vạch theo độ đông người

| Số người trong frame | Số frame | Dò đúng: CĐ-chọn / CĐ-tay | Bỏ cuộc: CĐ-chọn / CĐ-tay |
|---|---|---|---|
| 0–2 | 58 | 0.67 / 0.74 | 6.9% / 3.4% |
| 3–5 | 191 | 0.46 / 0.59 | 14.1% / 7.3% |
| 6 trở lên | 24 | 0.25 / 0.33 | 37.5% / 29.2% |

- **Càng đông người, bộ dò vạch càng hỏng**, với cả hai bộ ngưỡng. Hai kiểu hỏng: E bị kéo chéo theo viền người đứng hoặc quỳ sát cửa tàu, và bỏ cuộc khi người đứng ngay trên mép.
- **Bộ dò hoặc rất chính xác, hoặc hỏng hẳn:** khi dò được, sai số trung vị chỉ 1–2 px; khi hỏng thì lệch hàng trăm pixel.
- **Vì sao CĐ-chọn kém hơn CĐ-tay trên Fels:** CĐ-chọn có ngưỡng Canny cao hơn và Hough chặt hơn, đòi hỏi đoạn cạnh dài và rõ. Ở Moscow, ranh giới dài, tương phản cao và ít bị che, nên ngưỡng cao lọc được nhiễu. Ở Fels, mép sân ga bị người che thành từng đoạn ngắn, nên ngưỡng cao làm mất bằng chứng: bộ dò bỏ cuộc, hoặc đặt E lệch vào sân ga khiến R loại nhầm người thật. Đây là domain shift ở mức tham số.

### 7.3. Ví dụ

| Loại | Frame | Mô tả |
|---|---|---|
| Đúng | 1785, 3345 | Mọi người vi phạm được phát hiện, không có báo động sai |
| Sai một phần | 1590, 1605 | Đông người: phát hiện được một số người vi phạm, bỏ sót người bị che |
| Sai hẳn | 3510 | 6 người che kín mép sân ga: không dò được vạch, frame UNKNOWN (không báo SAFE) |
| Sai hẳn | 3825 | Người quỳ ở mép: E bị kéo lệch, R loại nhầm cả hai người thật |

![Hình 7](figures/raileye3d/failure_cases.jpg)

*Hình 7. Ví dụ đúng, sai một phần và sai hẳn trên Fels. Đỏ: DANGER, xanh lá: SAFE, xám: UNKNOWN, khung xám nét đứt: bị R loại là bóng phản chiếu, chấm tròn đặc cùng màu khung: điểm chân, đường trắng mảnh: vạch `L_safe` và `E` gán tay, hai vòng tròn tím ở hai góc đối diện của box: người vi phạm theo nhãn.*

## 8. Demo

```powershell
railguard demo           # mở http://127.0.0.1:8502/
```

- **Luồng:** tải ảnh lên (hoặc chọn 1 trong 8 ảnh mẫu) → chọn phía đường ray → bấm **Phân tích**.
- **Trang hiển thị:** kết luận của frame; ảnh kết quả (đặt cạnh baseline để so sánh); các bước trung gian kèm thời gian (số box người, dò được vạch hay phải dùng F, số bóng phản chiếu bị R/H loại); kết luận cho từng người.
- **Ảnh mẫu** minh hoạ từng bước và từng kiểu lỗi ở mục 7.3.
- **Thời gian:** khoảng 1–2 giây mỗi ảnh trên CPU.
- **Demo chạy đúng code của báo cáo:** `railguard demo --check` chạy lại toàn bộ pipeline trên 310 frame và **khớp kết quả đánh giá ở 310/310 frame**.

![Hình 8](figures/raileye3d/demo_ui.png)

*Hình 8. Giao diện demo với ảnh mẫu Fels, frame 450. Trái: hệ thống đề xuất; phải: baseline (cùng YOLO11m và ngưỡng CĐ-chọn, không có P/F/R/H). Vùng tô vàng: vùng nguy hiểm giữa vạch L và mép E dò được. Cả hai cùng phán 1 DANGER, 4 SAFE, khớp nhãn (5 người, 1 vi phạm).*

## 9. Kết luận và hướng phát triển

### 9.1. Kết luận

- Hệ thống phát hiện người vượt vạch an toàn từ một ảnh đạt **F1 0.752** trên ga test chấm một lần, **hơn baseline +0.151**, và không có báo động sai nào ở mức frame.
- **RQ1:** với dữ liệu huấn luyện khác miền, bộ dò vạch cổ điển là lựa chọn đúng; bộ dò học được thắng trong cùng miền nhưng không dò đúng frame nào ở ga ngoài trời.
- **RQ2:** bốn bước hình học chỉ dùng một ảnh (P, F, R, H), mỗi bước nhắm vào một nguồn lỗi đã đo được, cùng nhau cải thiện F1 +0.151.
- **RQ3:** nút thắt lớn nhất là detector với người bị che; nhờ nhãn vạch tự gán, lỗi được tách rõ theo từng module.

### 9.2. Hạn chế

1. **Chỉ có hai ga RailEye3D có ảnh**, nên kết luận end-to-end chỉ đại diện cho hai cảnh.
2. **Fels không hoàn toàn mù:** đã được xem khi thiết kế P/F/R/H. Không tham số nào được chọn trên Fels, nhưng phần thiết kế vẫn chịu ảnh hưởng.
3. **Stockerau nhỏ và dễ** (41 người vi phạm), nên nhiều lựa chọn được quyết định bằng quy tắc hoà, ví dụ CĐ-chọn với CĐ-tay.
4. **danger_zone khác miền** (ga ngầm, camera cầm tay), và nhãn vạch của nó là nhãn suy ra từ polygon. Một số ảnh Moscow đã được xem khi viết bộ dò vạch, nên số của CĐ-tay trên Moscow có thể lạc quan.
5. **Bước chọn bằng dữ liệu chỉ áp dụng cho tham số số;** cấu trúc các bước của bộ dò vạch vẫn do người viết thiết kế.
6. **Nhãn vạch do một người gán;** chưa đo sai số giữa hai lần gán.
7. **Trần 0.934:** 48 người đứng ngay trên vạch được nhãn tính là vi phạm; quy ước của nhãn chưa xác định được, và chọn dung sai trên test sẽ là rò rỉ dữ liệu.
8. **Prototype học thuật,** đo trên CPU; không dùng cho hệ thống an toàn thực tế.

### 9.3. Hướng phát triển

1. **Xin ảnh 4 ga RailEye3D còn lại** (1558 frame, 7043 người; nhãn đã có): vừa có val cùng miền đủ khó, vừa có test mù thật sự.
2. **Người bị che khuất:** họ vẫn có box ở độ tin cậy thấp (mục 6.4); cần cách phân biệt họ với bóng phản chiếu để hạ ngưỡng an toàn, ví dụ dựa vào vị trí so với E hoặc phát hiện đầu và vai.
3. **Làm R bền hơn khi E sai,** ví dụ chỉ áp R khi E có đủ bằng chứng.
4. **Bộ dò vạch học được cùng miền:** fine-tune YOLO-seg trên ảnh RailEye3D có nhãn vùng.
5. **Điểm chân bằng mắt cá** (phụ lục C): +0.025 F1 trên Fels; cần một val khó hơn Stockerau để chọn hợp lệ.
6. **Đưa tiền xử lý vào lưới chọn ngưỡng** (phụ lục B).

## Tài liệu tham khảo

[1] M. Wallner, D. Steininger, V. Widhalm, M. Schörghuber, C. Beleznai. *RGB-D Railway Platform Monitoring and Scene Understanding for Enhanced Passenger Safety.* ICPR 2020 International Workshops and Challenges, LNCS 12667, Springer, 2021. doi:10.1007/978-3-030-68787-8_47. Dữ liệu: https://github.com/raileye3d/raileye3d_dataset

[2] O. Zendel, M. Murschitz, M. Zeilinger, D. Steininger, S. Abbasi, C. Beleznai. *RailSem19: A Dataset for Semantic Rail Scene Understanding.* CVPR Workshops, 2019.

[3] J. Canny. *A Computational Approach to Edge Detection.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6):679–698, 1986.

[4] R. O. Duda, P. E. Hart. *Use of the Hough Transformation to Detect Lines and Curves in Pictures.* Communications of the ACM, 15(1):11–15, 1972.

[5] J. Matas, C. Galambos, J. Kittler. *Robust Detection of Lines Using the Progressive Probabilistic Hough Transform.* Computer Vision and Image Understanding, 78(1):119–137, 2000.

[6] M. A. Fischler, R. C. Bolles. *Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography.* Communications of the ACM, 24(6):381–395, 1981.

[7] M. Aly. *Real Time Detection of Lane Markers in Urban Streets.* IEEE Intelligent Vehicles Symposium, 2008.

[8] J. Redmon, S. Divvala, R. Girshick, A. Farhadi. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR, 2016.

[9] G. Jocher, J. Qiu. *Ultralytics YOLO11.* Phần mềm, 2024. https://github.com/ultralytics/ultralytics (phiên bản dùng trong đồ án: 8.4.215).

[10] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, C. L. Zitnick. *Microsoft COCO: Common Objects in Context.* ECCV, 2014.

[11] D. Maji, S. Nagori, M. Mathew, D. Poddar. *YOLO-Pose: Enhancing YOLO for Multi Person Pose Estimation Using Object Keypoint Similarity Loss.* CVPR Workshops, 2022.

[12] A. Torralba, A. A. Efros. *Unbiased Look at Dataset Bias.* CVPR, 2011.

[13] H. R. Künsch. *The Jackknife and the Bootstrap for General Stationary Observations.* The Annals of Statistics, 17(3):1217–1241, 1989.

[14] Roboflow Universe. *Metro Detection* (bộ dữ liệu, xuất ngày 14/11/2026, 640 ảnh, nhãn polygon "danger-zone"). Giấy phép CC BY 4.0. https://universe.roboflow.com/study-jzyvf

[15] G. Bradski. *The OpenCV Library.* Dr. Dobb's Journal of Software Tools, 2000.

[16] R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004.

[17] D. Hoiem, A. A. Efros, M. Hebert. *Putting Objects in Perspective.* CVPR, 2006.

[18] R. C. Gonzalez, R. E. Woods. *Digital Image Processing*, 4th ed. Pearson, 2018.

[19] D. Neven, B. De Brabandere, S. Georgoulis, M. Proesmans, L. Van Gool. *Towards End-to-End Lane Detection: an Instance Segmentation Approach.* IEEE Intelligent Vehicles Symposium (IV), 2018.

---

## Phụ lục A. Giai đoạn phát triển

Trước khi có protocol chọn ngưỡng bằng dữ liệu, bộ dò vạch dùng ngưỡng chỉnh tay (CĐ-tay) và mọi lựa chọn dựa trên Stockerau. Các số trên Fels ở phụ lục này là **"dev-test"**: Fels đã được xem khi thiết kế, nên chúng lạc quan và **không phải kết quả chính thức**.

**A.1. Hệ thống với CĐ-tay trên Fels:** P 0.963, R 0.667, **F1 0.788** (TP/FP/FN 257/10/128). Cao hơn hệ thống đề xuất 0.037 (CI 95% +0.004 đến +0.073); toàn bộ chênh lệch đến từ bộ dò vạch (mục 7.2). Không đổi sang CĐ-tay sau khi thấy kết quả test, vì như vậy là chọn theo tập test.

**A.2. Bảy biến thể bộ dò vạch với ngưỡng chỉnh tay** (τ = 25 px):

| Biến thể | Val: bỏ cuộc | Val: ≤ 25 px | Test: bỏ cuộc | Test: ≤ 25 px | Test: IoU vùng |
|---|---|---|---|---|---|
| **`hsv_canny_hough`** (được chọn) | **0%** | **89%** | 8.4% | 58% | **0.871** |
| `lab_canny_hough` | 0% | 73% | 8.4% | 60% | 0.864 |
| `hybrid_region_evidence` | 2.7% | 76% | 5.5% | 47% | 0.857 |
| `hsv_hough_cluster` | 10.8% | 57% | 20.9% | 15% | 0.605 |
| `lab_hough_cluster` | 8.1% | 78% | 26.7% | 13% | 0.525 |
| `hsv_hough_ransac` | 2.7% | 65% | 23.1% | 7% | 0.559 |
| `lab_hough_ransac` | 8.1% | 70% | 29.7% | 3% | 0.459 |

**A.3. Chọn `conf` và imgsz** (giai đoạn đầu, với YOLO11n, chưa có P/F/R/H): quét `conf` 0.10–0.80 × imgsz 640/1280 trên Stockerau, chọn `conf` 0.50, imgsz 1280 (F1 val 0.935, so với 0.923 ở `conf` mặc định 0.25). Dùng thẳng YOLO11n-pose làm detector chỉ bắt được 18% số người, nên bị loại. Chi tiết: [RESULTS_PHASE1.md](RESULTS_PHASE1.md).

## Phụ lục B. Tiền xử lý toàn ảnh: CLAHE và gamma

Áp lên ảnh đưa vào bộ dò vạch (YOLO11m vẫn nhận ảnh gốc), ngưỡng giữ nguyên, chỉ chạy trên Stockerau. Quy tắc khai báo trước: chỉ báo cáo, cấu hình cuối giữ ảnh gốc dù kết quả thế nào.

| Tiền xử lý | CĐ-chọn: dò đúng | CĐ-chọn: F1 | CĐ-tay: dò đúng | CĐ-tay: F1 |
|---|---|---|---|---|
| **Ảnh gốc** | 0.811 | **0.963** | **0.946** | **0.963** |
| CLAHE (clip 2.0, lưới 8×8, kênh L) | **0.892** | 0.937 | 0.703 | 0.923 |
| Gamma 1.4 (làm sáng) | 0.703 | 0.963 | 0.838 | 0.950 |
| Gamma 0.7 (làm tối) | **0.892** | 0.963 | 0.622 | 0.950 |

- Không biến thể nào cho F1 cao hơn ảnh gốc.
- Với CĐ-tay (ngưỡng đặt trên ảnh gốc), mọi phép tiền xử lý đều làm bộ dò kém đi: đổi ảnh đầu vào thì ngưỡng không còn hợp.
- Với CĐ-chọn, CLAHE dò đúng thêm 3 frame nhưng F1 giảm: ở frame 90 và 120, E bị đặt lệch vào sân ga và R loại nhầm 2 người vi phạm, đúng kiểu lỗi ở mục 7.1.
- Stockerau chỉ có 41 người vi phạm (mỗi người ≈ 0.013 F1), nên các chênh lệch này chưa đủ để kết luận chắc chắn.

## Phụ lục C. Điểm chân: tâm đáy box hay mắt cá chân

Chạy trên pipeline đề xuất với YOLO11m-Pose. Quy tắc khai báo trước: chọn theo F1 trên Stockerau, hoà thì giữ tâm đáy box.

| Điểm chân | F1 Stockerau | F1 Fels | Δ F1 Fels (CI 95%) |
|---|---|---|---|
| **Tâm đáy box (đề xuất)** | 0.963 | 0.752 | — |
| Mắt cá (độ tin cậy ≥ 0.35), thiếu thì dùng tâm đáy box | 0.963 | 0.777 | +0.025 (+0.007 đến +0.046) |
| Mắt cá, thiếu thì UNKNOWN | 0.962 | 0.752 | +0.001 (−0.022 đến +0.028) |

Stockerau không phân biệt được nên giữ tâm đáy box. Trên Fels, mắt cá hơn +0.025; vì là kết quả test nên chỉ ghi nhận như hướng phát triển.

## Phụ lục D. Tái lập

```powershell
# Chọn ngưỡng bộ dò vạch, train bộ dò học được
railguard m2-select --jobs 12
railguard seg-m2 export
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0
# Không có GPU: dùng --device cpu (chậm hơn nhiều), hoặc đặt sẵn best.pt vào outputs/real_eval/seg_m2/train/weights/

# Mốc CĐ-tay (phụ lục A, cột CĐ-tay ở mục 6.3, bảng 2×2 ở mục 6.4). Chạy trước G2/G3:
# G2/G3 dùng lại cache YOLO trên CPU của lượt này, và G3 so với cấu hình CĐ-tay (phụ lục A.1)
railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3

# Chọn trên val, khoá code, chấm Fels một lần, phân tích lỗi, đổi chiều
railguard g2 --jobs 12
railguard g3 --jobs 12
railguard g4 --jobs 12
railguard g5-swap --jobs 12

# Phân tích bổ sung (chỉ đọc kết quả hoặc chỉ để báo cáo)
python -m railguard.confusion          # Hình 4: confusion matrix
python -m railguard.station_compare    # mục 6.2: so sánh theo từng ga
python -m railguard.detector_eval      # mục 6.4: AP của YOLO11m, Hình 6
python -m railguard.preprocess_eval    # phụ lục B
python -m railguard.footpoint_eval     # phụ lục C

# Giai đoạn phát triển (phụ lục A): bảy biến thể bộ dò vạch với ngưỡng chỉnh tay (A.2), bảng 2×2 với YOLO11n
railguard eval-lines --method all --jobs 4 --out outputs/real_eval/line_eval
railguard eval-factorial --boundary-method hsv_canny_hough --out outputs/real_eval/factorial_test_hsv_canny_hough

# Hình
python scripts/make_report_figures.py            # cần ảnh RailEye3D
python scripts/make_report_figures.py ablation   # chỉ Hình 5
```

Kết quả nằm trong `outputs/real_eval/`. Nhật ký quyết định có ghi thời gian: [`docs/DECISIONS.txt`](DECISIONS.txt) (bản sao của `outputs/real_eval/DECISIONS.txt`); mã băm chốt nhãn vạch: [`docs/labels_frozen.sha256`](labels_frozen.sha256).
