# RailGuard: Phát hiện hành khách vượt vạch an toàn sân ga từ một ảnh

> **CS406 · Xử lý ảnh và Ứng dụng** · Nhóm **Train Drivers** · GVHD: Cáp Phạm Đình Thăng
>
> | Thành viên | MSSV |
> |---|---|
> | Nguyễn Tuấn Kiệt | 24520016 |
> | Cao Hoàng Phúc | 24520026 |
> | Trần Ngọc Duy | 24520401 |
> | Vũ Văn Đạt | 24520298 |
>
> Số liệu đo ngày 29/11–01/12/2026. Số liệu chi tiết: [RESULTS.md](RESULTS.md); quy tắc của protocol v2: [PROTOCOL_V2.md](PROTOCOL_V2.md); giai đoạn chọn ngưỡng detector: [RESULTS_PHASE1.md](RESULTS_PHASE1.md). Nhật ký quyết định có ghi thời gian: `outputs/real_eval/DECISIONS.txt`.

## Tóm tắt

- **Bài toán:** từ **một ảnh** của camera gắn trên tàu, phát hiện hành khách **đứng vượt vạch an toàn** ở sân ga.
- **Phương pháp:** hệ thống có hai nhánh.
  - **Dò vạch** bằng xử lý ảnh cổ điển (mặt nạ màu, Canny, Hough/RANSAC, điểm tụ).
  - **Phát hiện người** bằng YOLO11 có sẵn.
  - Thêm **bốn luật hình học** tự thiết kế (R, F, P, H) để xử lý bóng phản chiếu trên thân tàu và trường hợp mép sân ga bị người che.
- **Thực nghiệm:** chia dữ liệu theo ga, mọi quy tắc chọn được khai báo trước khi chạy. Có hai giai đoạn:
  - **v1 (phát triển):** ngưỡng bộ dò vạch chỉnh tay; F1 trên ga test Fels **0.788**. Fels đã được xem khi thiết kế, nên đây chỉ là con số "dev-test".
  - **v2 (kiểm chứng):** ngưỡng bộ dò vạch **chọn lại bằng dữ liệu** trên bộ danger_zone (14 ga tàu điện ngầm Moscow); code được **khoá bằng mã băm**, rồi chấm Fels **đúng một lần**: F1 **0.752**. Đây là **kết quả test chính thức**.
- **So với cấu hình gốc** (YOLO11n + bộ dò vạch, F1 0.649): **+0.103** (v2) và +0.140 (v1). Ở mức frame, cả hai **không có báo động sai nào**.
- **Phát hiện chính:**
  1. **Detector là nút thắt lớn nhất:** người bị bỏ sót là người bị che từ 50% trở lên, và model lớn hơn cũng không bắt được họ.
  2. **Bốn luật hình học có hiệu quả** với cả hai bộ ngưỡng (+0.14 đến +0.16 F1).
  3. **Domain shift:** cả ngưỡng chọn trên ga ngầm lẫn model học được (YOLO11n-seg) đều kém hơn khi chuyển sang ga ngoài trời. v2 thấp hơn v1 0.037 hoàn toàn vì lý do này.
  4. **Cổ điển hay học được tuỳ vào ga:** bộ dò học được thắng ở cả 4 ga ngầm Moscow, bộ dò cổ điển thắng ở cả 2 ga ngoài trời (mục 6.2.5).
  5. **Tập val phải cùng miền và đủ khó:** khi dùng ga khó làm val, quy trình tự chọn lại ngưỡng chỉnh tay của v1 (mục 6.6).

---

## 1. Giới thiệu

### 1.1. Bối cảnh

Trên sân ga, **vạch an toàn** là dải sơn (thường màu vàng hoặc trắng) chạy song song với mép sân ga, cách mép một khoảng. Vùng nằm giữa vạch và mép sân ga là **vùng nguy hiểm**:
- khi tàu vào hoặc rời ga, người đứng trong vùng này có thể bị thân tàu va quệt, bị luồng gió của tàu kéo, hoặc mất thăng bằng và rơi xuống đường ray;
- lúc lên xuống tàu, hành khách thường chen ra sát cửa và bước qua vạch, nhất là khi sân ga đông.

Hiện nay, việc nhắc hành khách đứng sau vạch chủ yếu dựa vào nhân viên sân ga, loa thông báo và camera cố định trên sân ga. Cách làm này có hai hạn chế:
- **Khó bao quát:** sân ga dài, có thể dài hàng trăm mét, và khi đông khách thì một người hoặc một vài camera cố định khó theo dõi hết.
- **Phải lắp ở từng ga:** mỗi ga cần hệ thống camera và người giám sát riêng.

Một hướng khác là gắn camera **trên thân tàu**, nhìn dọc sân ga. Bộ dữ liệu RailEye3D [1] được thu theo cách này. Khi tàu dừng ở ga nào, camera nhìn sân ga đó từ đúng góc gần cửa tàu, nên chỉ cần lắp thiết bị trên tàu là giám sát được mọi ga tàu đi qua.

### 1.2. Động lực

- **Cảnh báo sớm:** nếu tự động phát hiện được người đứng vượt vạch, hệ thống có thể báo cho lái tàu hoặc nhân viên trước khi tàu vào ga, đóng cửa hoặc khởi hành.
- **Một hệ thống cho mọi ga:** camera trên tàu thấy nhiều ga khác nhau. Một phương pháp dò vạch tự động trên từng ảnh dùng được ngay ở ga mới, không cần hiệu chỉnh hay thu dữ liệu riêng cho từng ga.
- **Phù hợp với xử lý ảnh:** vạch an toàn có màu sơn đặc trưng và gần thẳng trong ảnh. Đây là đối tượng phù hợp với các kỹ thuật kinh điển: tách màu, dò cạnh, biến đổi Hough, RANSAC, điểm tụ. Ngược lại, gần như không có dữ liệu có nhãn vạch để huấn luyện mạng nơ-ron.
- **Câu hỏi thực nghiệm:** ngoài việc xây dựng hệ thống, đồ án muốn trả lời: lỗi chủ yếu nằm ở bước dò vạch hay bước phát hiện người; và tham số hoặc mô hình học từ một loại ga (ga ngầm) có dùng được cho loại ga khác (ga ngoài trời) hay không.

### 1.3. Phát biểu bài toán

| | |
|---|---|
| **Input** | Một ảnh RGB 1088×1920 từ camera gắn trên thân tàu đang đỗ, kèm phía đường ray trong ảnh (thông số lắp camera, không phải hiệu chỉnh) |
| **Output** | Mỗi người: **SAFE** (an toàn), **DANGER** (vượt vạch) hoặc **UNKNOWN** (không đủ bằng chứng). Mỗi frame: có hoặc không phải cảnh báo |
| **Đánh giá** | So với nhãn `beyond_safety_line` (vượt vạch an toàn) của RailEye3D; độ đo chính là F1 theo người |

**Trong phạm vi:** một ảnh RGB; tự động dò vạch an toàn và mép sân ga; phát hiện nhiều người trong ảnh, kể cả người bị che hoặc bị cắt ở biên ảnh.

**Ngoài phạm vi:** nhận dạng danh tính hay hành vi khác (ngã, chen lấn); theo dõi qua nhiều frame; bảo đảm thời gian thực; phân biệt người đang lên xuống tàu hợp lệ.

### 1.4. Thách thức

- **Chỉ có một ảnh:** mỗi lần dừng là một ga mới, hệ thống phải phán ngay từ frame đầu tiên, không dùng thông tin của các frame trước và không có thời gian hiệu chỉnh. Vì vậy vạch phải được dò tự động trên từng ảnh.
- **Người bị che:** khách chen sát cửa tàu, người đứng sau bị che phần lớn cơ thể.
- **Bóng phản chiếu:** thân tàu bằng thép phản chiếu hành khách, và detector phát hiện cả các "người giả" này.
- **Vạch khó dò:** màu sơn khác nhau giữa các ga, vạch và mép sân ga bị người che thành từng đoạn ngắn, chịu ảnh hưởng của phối cảnh và ánh sáng.
- **Thiếu dữ liệu:** dữ liệu không có toạ độ vạch, và chỉ có ảnh của hai ga.

### 1.5. Đóng góp

Đồ án **không đề xuất mô hình mới**. Đồ án kết hợp các kỹ thuật kinh điển (Canny, Hough, RANSAC, mặt nạ màu, điểm tụ) với detector có sẵn, và đóng góp ba điểm:
1. **Bốn luật hình học chỉ dùng một ảnh** (R, F, P, H), mỗi luật nhắm vào một nguồn lỗi đã đo được trên dữ liệu thật: bóng phản chiếu trên thân tàu, mép sân ga bị che, và viền người bị nhầm thành vạch.
2. **Nhãn vạch tự gán** để đo trực tiếp chất lượng bộ dò vạch và tách lỗi theo từng module.
3. **Thiết kế thực nghiệm chặt chẽ:** chia theo ga, khai báo quy tắc trước khi chạy, khoá code và chấm test một lần, so sánh bộ dò cổ điển với bộ dò học được, kiểm tra đổi chiều.

## 2. Các công trình liên quan

### 2.1. Giám sát sân ga và hiểu cảnh đường sắt

- **RailEye3D** [1] giới thiệu bộ dữ liệu từ camera RGB-D gắn trên tàu, quay tại các sân ga ở Áo, với nhãn người và thuộc tính "vượt vạch an toàn" (`beyond_safety_line`). Đồ án dùng nhãn người và thuộc tính này để chấm điểm, nhưng **chỉ dùng ảnh RGB** và **không dùng chiều sâu**.
- **RailSem19** [2] là bộ dữ liệu phân đoạn ngữ nghĩa cảnh đường sắt nhìn từ buồng lái. Bộ này có nhãn đường ray và nhiều lớp hạ tầng, nhưng không có vạch an toàn trên sân ga và không nhìn từ thân tàu.
- Cả hai bộ đều **không có toạ độ vạch an toàn**. Vì vậy đồ án tự gán nhãn L/E để đo trực tiếp chất lượng bộ dò vạch (mục 3.2).

### 2.2. Dò cạnh, đường thẳng và vạch kẻ

- **Canny** [3] cho bản đồ cạnh mảnh nhờ lọc Gauss, ngưỡng kép và nối cạnh (hysteresis). Đây là bước đầu của bộ dò vạch.
- **Biến đổi Hough** [4] chuyển việc tìm đường thẳng thành bỏ phiếu trong không gian tham số. OpenCV hiện thực bản xác suất (Progressive Probabilistic Hough Transform [5]) trả về các đoạn thẳng; hai tham số "ngưỡng phiếu" và "độ dài tối thiểu" chính là hai tham số được chọn lại ở v2.
- **RANSAC** [6] khớp mô hình bền vững với điểm ngoại lai. Đồ án dùng RANSAC để khớp đường thẳng từ các điểm cạnh, và để suy ra L/E từ polygon của danger_zone.
- **Dò vạch kẻ đường** trên ô tô [7] cũng theo chuỗi lọc theo màu và hướng, rồi khớp đường bằng Hough/RANSAC. Bài toán của đồ án gần với hướng này, nhưng khác ở hai điểm: camera nhìn dọc sân ga từ thân tàu, và vạch thường bị người che.
- **Điểm tụ và phối cảnh** [16]: các đường song song trên mặt đất (vạch sơn, mép sân ga) hội tụ về cùng một điểm tụ. Bộ dò vạch dùng ràng buộc này để chọn cặp (L, E).
- **Không gian màu HSV/LAB** [18] tách màu sơn khỏi độ sáng, nên mặt nạ màu ít nhạy với bóng râm hơn so với RGB.

### 2.3. Phát hiện người và ước lượng tư thế

- **YOLO** [8] phát hiện vật thể một bước, nhanh. Đồ án dùng **YOLO11** [9] của Ultralytics với trọng số huấn luyện sẵn trên **COCO** [10] (lớp `person`), không huấn luyện lại.
- **YOLO-Pose** [11] dự đoán thêm keypoint (gồm mắt cá chân) trong cùng một lần chạy. Đồ án dùng YOLO11-Pose để so sánh điểm chân bằng mắt cá với tâm đáy box (mục 6.3.3).
- **Hình học vật thể trong phối cảnh** [17]: chiều cao ảnh của một người tỉ lệ với khoảng cách tới camera ở cùng vị trí trên mặt đất. Đây là cơ sở của luật **H**: khoảng cách L→E tại chân một người tỉ lệ với chiều cao box của người đó.

### 2.4. Domain shift và đánh giá

- **Dataset bias** [12]: mô hình học trên một bộ dữ liệu thường giảm mạnh khi chuyển sang bộ khác. Đồ án gặp đúng hiện tượng này khi dùng dữ liệu ga ngầm Moscow (mục 6.2.3, 7.2).
- **Bootstrap theo khối** [13] ước lượng khoảng tin cậy cho dữ liệu có tương quan theo thời gian, như các frame liền nhau trong video.

## 3. Dữ liệu

### 3.1. RailEye3D: phát hiện vi phạm

| | Stockerau (val) | Fels (test) |
|---|---|---|
| Frame có nhãn | 37 | 273 |
| Người / người vi phạm | 252 / 41 (16%) | 1039 / 385 (37%) |
| Đặc điểm | Người đứng xa mép, mép sân ga ít bị che | Khách chen sát cửa tàu, mép sân ga thường bị che |

- **Nguồn:** RailEye3D [1], repo chính thức `raileye3d/raileye3d_dataset` (nhãn người và thuộc tính `beyond_safety_line`); ảnh do tác giả dataset cấp theo giấy phép phi thương mại. RailEye3D có 10 chuỗi ảnh ở 6 ga; nhóm chỉ có ảnh của 2 chuỗi ở 2 ga.
- **Nhãn của dataset:** gán thủ công, cách nhau 15 frame; gồm box người, track ID, mức che khuất và thuộc tính `beyond_safety_line` (True/False).
- **Chia theo ga**, nên không có frame nào của cùng một video nằm ở hai tập.

![Hình 1](figures/raileye3d/stations.jpg)

*Hình 1. Một frame của mỗi ga, với nhãn vạch tự gán (vàng: L_safe, cam: L_track, xanh: E) và nhãn người (đỏ: vượt vạch, xanh lá: an toàn). Ở Stockerau người đứng xa mép; ở Fels khách chen sát cửa tàu và che mép sân ga.*

> Hình 1, 3, 5 tạo từ ảnh RailEye3D bằng `python scripts/make_report_figures.py`. Ảnh RailEye3D có giấy phép phi thương mại và không được chia sẻ lại, nên các hình này nằm trong `docs/figures/raileye3d/` và không được commit; chạy script trên máy có dữ liệu để tạo lại.

### 3.2. Nhãn vạch do nhóm tự gán

RailEye3D không có toạ độ vạch, nên nhóm tự gán bằng công cụ web `railguard label-lines`.
- Mỗi frame có ba đường: `L_safe` (mép vạch sơn phía sân ga), `L_track` (mép vạch phía đường ray) và `E` (mép sân ga).
- Gán theo keyframe, nội suy giữa các keyframe, rồi kiểm tra bằng mắt từng frame có nhãn người (37/37 và 273/273). Công cụ gán không hiển thị box người hay nhãn vi phạm.
- Nhãn được **chốt bằng SHA-256** trước mọi lượt đánh giá.
- Bộ nhãn này chỉ dùng để **chọn trên val** và **chẩn đoán trên test** (đo sai số bộ dò vạch, tách lỗi theo module), không dùng để train. **Pipeline chạy thật không bao giờ dùng vạch gán tay** (mục 4.1).

### 3.3. danger_zone: chọn ngưỡng bộ dò vạch ở v2

| | Train | Val | Test |
|---|---|---|---|
| Ga Moscow | 10 | 2 | 2 |
| Ảnh (ảnh nhãn tin cậy) | 445 (336) | 80 (55) | 115 (58) |
| Loại ranh giới (ảnh tin cậy) | vàng 143, trắng 72, dải tối 121 | vàng 27, đổi màu đá 28 | vàng 25, trắng 22, dải tối 11 |

- **Nguồn:** Roboflow Universe, bộ "Metro Detection" [14] (giấy phép CC BY 4.0). Ảnh 720×1280 cắt từ 17 video quay bằng điện thoại.
- **Nhãn gốc** là polygon vùng nguy hiểm; L và E được fit từ hai cạnh dài của polygon.
- **Quy ước khác RailEye3D:** polygon dừng ở **mép phía đường ray** của dải sơn. Khi chấm trên danger_zone, bộ dò vạch báo mép này; trên RailEye3D, nó báo mép phía sân ga.

![Hình 2](figures/danger_zone_examples.jpg)

*Hình 2. Ba loại ranh giới trong danger_zone (sơn vàng, dải sáng, dải tối) với L và E suy ra từ polygon. Ga ngầm, camera cầm tay: khác hẳn góc nhìn của RailEye3D.*

### 3.4. Vai trò của từng tập

| | v1: giai đoạn phát triển | v2: kiểm chứng |
|---|---|---|
| Ngưỡng bộ dò vạch | Chỉnh tay trên vài ảnh (Stockerau, vài ảnh Moscow) | Train: danger_zone 10 ga; val: danger_zone 2 ga + Stockerau |
| Phương pháp dò vạch, detector, R/F/P/H | Chọn trên Stockerau | Chọn trên Stockerau |
| Test | Fels, đã xem khi thiết kế ("dev-test") | Fels, **chạy một lần** sau khi khoá code |

**Không có rò rỉ dữ liệu:** mọi tập chia theo ga, và ở v2 không tham số nào được chọn trên Fels. Hạn chế đã biết: Fels đã được xem khi phân tích lỗi để thiết kế các luật R/F/P/H (mục 9.2).

**Vì sao RailEye3D chỉ có val và test, không có train.** Hệ thống **không học tham số nào trên RailEye3D**, nên không cần tập train trên bộ này. Mỗi tham số đều có một nơi học hoặc chọn rõ ràng, và không tham số nào lấy từ Fels:

| Tham số | Học / chọn ở đâu | Vai trò của tập đó |
|---|---|---|
| Trọng số YOLO11 (detector người) | COCO [10], dùng nguyên trọng số có sẵn, không fine-tune | Train (bên ngoài) |
| Ngưỡng bộ dò vạch ở v2 (hệ số Canny, ngưỡng phiếu và độ dài tối thiểu của Hough) | Dò lưới trên danger_zone train, giữ top 5, chọn trên danger_zone val + Stockerau | Train → val |
| Trọng số YOLO11n-seg (bộ dò vạch học được, đối chứng) | Fine-tune trên danger_zone train, dừng sớm theo danger_zone val | Train → val |
| `conf`, imgsz của YOLO; κ của luật H; phương pháp dò vạch; bật/tắt R, F, P, H; cỡ detector | Stockerau | Val |
| Biên của luật R (0.5 × bề rộng box) | Cố định từ trước, không quét | — |
| Toàn bộ cấu hình | Chấm một lần trên Fels | Test |

Như vậy tập "train" của đồ án là danger_zone train (cho bộ dò vạch) và COCO (cho detector), còn RailEye3D chỉ đóng vai trò val và test. Đồ án cũng không thể tách thêm một ga RailEye3D làm train: chỉ có hai ga có ảnh (bốn ga còn lại chỉ có annotation), và dùng một trong hai ga để train thì sẽ không còn ga val hoặc test độc lập. Có thêm ảnh các ga này là hướng phát triển đầu tiên (mục 9.3).

## 4. Phương pháp

### 4.1. Tổng quan pipeline

```
Ảnh ─► Nhánh người: YOLO11m → box người
  │            │
  │            ▼ (P) che box người
  └────► Nhánh vạch: mặt nạ màu → Canny → Hough/RANSAC → chọn cặp (L, E)
               │
               ├─ tìm được L và E ──► (R) loại box có chân nằm bên kia E quá 0.5 × bề rộng box
               └─ không tìm được ──► (F) chỉ dò L, E = biên ảnh ──► (H) loại box có chân vượt L > 0.507 × chiều cao + 0.5 × bề rộng
                                               │
                                               ▼
                           Phán quyết: chân vượt L → DANGER; không có vạch → UNKNOWN
```

**L** là vạch an toàn (mép phía sân ga của dải sơn), **E** là mép sân ga. Vùng nguy hiểm **Z** nằm giữa L và E. Chân của mỗi người lấy ở tâm cạnh đáy của box.

**Hai nhánh dùng kết quả của nhau.** Pipeline luôn dùng **vạch tự dò**; vạch gán tay chỉ dùng trong thí nghiệm, để đo riêng chất lượng từng module.

| Chỗ dùng | Dữ liệu lấy từ nhánh kia |
|---|---|
| Luật **P** (trong nhánh vạch) | Box người từ YOLO, để xoá cạnh của người trước bước Hough |
| Luật **R** (trong nhánh người) | E tự dò, để loại bóng phản chiếu |
| Luật **H** (trong nhánh người) | L tự dò, khi bộ dò vạch chỉ tìm được L |
| **Phán quyết** | L, E tự dò, để so với điểm chân |

Vì phụ thuộc như vậy nên lỗi có thể lan giữa hai nhánh: khi E bị dò lệch vào trong sân ga, luật R loại nhầm người thật (mục 7.1).

![Hình 3](figures/raileye3d/pipeline_steps.jpg)

*Hình 3. Pipeline cuối v2 trên Fels frame 4065. (a) Ảnh đầu vào. (b) YOLO11m tìm 4 box (gồm 1 bóng phản chiếu trên thân tàu); bộ dò vạch tìm L (vàng) và E (xanh). (c) R loại box có chân nằm bên kia E (khung xám nét đứt); 2 người vượt vạch được phán DANGER (đỏ), người còn lại SAFE (xanh lá).*

### 4.2. Tiền xử lý ảnh

Hệ thống **không có một bước tiền xử lý chung áp lên cả ảnh**. Mỗi nhánh có tiền xử lý riêng, gắn với mục đích của nhánh đó:

| Nhánh | Các bước | Mục đích |
|---|---|---|
| Bộ dò vạch: mặt nạ màu | Chuyển BGR sang HSV hoặc LAB [18]. Màu vàng dùng ngưỡng cố định. Màu trắng dùng **ngưỡng thích nghi theo từng ảnh**, tính từ phân vị 90 của kênh độ sáng (V hoặc L). Khi vùng "vàng" chiếm hơn 23% ảnh (thường là nền đá màu ấm), ngưỡng được siết lại để chỉ giữ dải sơn đậm hoặc sáng | Tách màu sơn khỏi độ sáng; tự bù cho độ phơi sáng khác nhau giữa các ảnh mà không cần cân bằng sáng toàn ảnh |
| | Phép mở hình thái 3×3, rồi phép đóng 5×5 trên từng mặt nạ | Xoá đốm nhiễu nhỏ, nối các đoạn sơn bị đứt |
| Bộ dò vạch: nhánh cạnh | Ảnh xám, lọc Gauss 5×5, rồi Canny [3] | Giảm nhiễu hạt trước khi lấy cạnh |
| Luật P (che người) | Tạo mask từ box người, co vào (erode) một biên 1.4% cạnh ngắn của ảnh, rồi xoá điểm cạnh bên trong trước bước Hough | Bỏ viền người khỏi bản đồ cạnh, nhưng không xoá nhầm mép sân ga ngay sát chân người do box bị lệch |
| Detector YOLO11 | Tiền xử lý mặc định của Ultralytics: letterbox về 1280 (giữ tỉ lệ, đệm biên), chuẩn hoá giá trị điểm ảnh về [0, 1] | Giống cách model được huấn luyện trên COCO |

Mọi ngưỡng kích thước của bộ dò vạch (ngưỡng phiếu và độ dài tối thiểu của Hough, biên co của P) đều **tính theo tỉ lệ cạnh ngắn của ảnh**. Nhờ vậy không cần resize ảnh khi chuyển giữa danger_zone (720×1280) và RailEye3D (1088×1920).

**Tiền xử lý toàn ảnh (M1) có trong code nhưng không dùng.** Module [preprocessing.py](../railguard/preprocessing.py) hiện thực CLAHE trên kênh L, hiệu chỉnh gamma bằng bảng tra (LUT), lọc Gauss/trung vị, cân bằng histogram, nén vùng chói và exposure fusion. Cấu hình cuối (cả v1 và v2) đưa **ảnh gốc** vào cả bộ dò vạch lẫn detector, vì:
- mọi ngưỡng của bộ dò vạch đều được đặt (v1) và chọn lại (v2) trên ảnh gốc; CLAHE hay gamma làm thay đổi màu và độ tương phản của sơn, nên muốn bật M1 thì phải chọn lại toàn bộ ngưỡng;
- phần bù phơi sáng đã nằm sẵn trong ngưỡng trắng thích nghi theo từng ảnh;
- detector dùng trọng số COCO có sẵn, giữ ảnh gốc giúp phân phối ảnh đầu vào giống lúc huấn luyện;
- kiểm tra trên val cho thấy không phép M1 nào cải thiện F1 (mục 6.2.6).

### 4.3. Nhánh dò vạch

**Bảy phương pháp cổ điển** (hiện thực bằng OpenCV [15]) theo cùng một khung: mặt nạ màu tách sơn vàng/trắng, Canny lấy cạnh trên mặt nạ và trên ảnh xám, tìm đường thẳng, rồi chọn cặp (L, E). Chúng khác nhau ở:
- **không gian màu** để tách sơn: HSV hoặc LAB;
- **cách gom đoạn thẳng thành đường:** Hough trực tiếp (`canny_hough`), phân cụm các đoạn (`hough_cluster`) hoặc khớp bằng RANSAC (`hough_ransac`).

Ghép hai yếu tố cho 6 biến thể: `hsv_canny_hough`, `lab_canny_hough`, `hsv_hough_cluster`, `lab_hough_cluster`, `hsv_hough_ransac`, `lab_hough_ransac`. Biến thể thứ 7, `hybrid_region_evidence`, dùng thêm bằng chứng vùng (sàn sân ga sáng chuyển sang hố ray tối).

**Chọn cặp (L, E).** Ảnh có nhiều đường thẳng giả (gạch lát, bóng phản chiếu, viền người), nên mỗi cặp ứng viên được kiểm tra:
- **L:** dọc đường phải có vệt sơn hẹp, bề rộng đều; phía an toàn phải là nền sân ga.
- **E:** mép thật là nơi sàn sáng chuyển sang hố ray tối; loại viền tối của chính vạch sơn và bóng phản chiếu trên thân tàu.
- **Cặp:** L và E phải hội tụ về cùng một điểm tụ [16]. Cặp có điểm cao nhất được chọn; nếu không cặp nào đủ tin cậy thì bộ dò **bỏ cuộc** (không trả vạch).

**Hai luật đi kèm bộ dò vạch:**

| Luật | Cách làm | Vì sao cần |
|---|---|---|
| **P** (che người) | Xoá điểm cạnh nằm trong box người trước bước Hough | Viền người bị nhầm thành vạch |
| **F** (chỉ có L) | Khi không tìm được E, tìm riêng L (đường có sơn phía đường ray và không có sơn phía sân ga), thay E bằng biên ảnh để vẫn phán được "vượt L" | Ở frame đông người, khách đứng sát cửa tàu che mất mép sân ga |

**Bộ dò vạch học được (đối chứng):** fine-tune YOLO11n-seg để tô vùng nguy hiểm trên danger_zone, rồi fit hai cạnh của mask thành L và E bằng RANSAC. Bộ dò này dùng để trả lời câu hỏi "cổ điển hay học được" (mục 6.2.5). Tham số huấn luyện ở mục 5.4.

### 4.4. Nhánh phát hiện người

- **Detector:** YOLO11 [9] với trọng số COCO [10] có sẵn, **không train lại**: RailEye3D chỉ có ảnh của hai ga và cả hai đã dùng làm val và test, nên không còn dữ liệu cùng miền để fine-tune. Cấu hình cuối: YOLO11m, `conf` 0.50, imgsz 1280 (chọn trên val, mục 6.3).
- **Điểm chân:** tâm cạnh đáy của box. Cách thay thế là mắt cá chân từ YOLO11m-Pose [11] (mục 6.3.3).

**Hai luật lọc sau detector:**

| Luật | Cách làm | Vì sao cần |
|---|---|---|
| **R** (lọc phản chiếu) | Loại box có chân nằm bên kia E quá 0.5 × bề rộng box | Thân tàu bằng thép phản chiếu hành khách, và YOLO phát hiện cả bóng phản chiếu |
| **H** (E theo chiều cao) | Khi chỉ có L (luật F), ước lượng E tại chân mỗi người bằng L + κ × chiều cao box (κ = 0.507, trung vị trên nhãn val), rồi áp luật R | Do phối cảnh [17], khoảng cách L→E tỉ lệ với chiều cao người đứng ở cùng độ sâu (trên val: 0.51 × chiều cao, ổn định hơn nhiều so với bề rộng) |

### 4.5. Phán quyết

Với mỗi người, xét điểm chân nằm bên nào của L và E (dấu của khoảng cách điểm–đường thẳng):

| Vị trí điểm chân | Kết quả |
|---|---|
| Phía an toàn của L | **SAFE** |
| Giữa L và E | **DANGER** |
| Vượt qua E | **DANGER** |
| Frame không có vạch | **UNKNOWN** |
| Ngoài vùng quan sát | **UNKNOWN** |

Hệ thống **không bao giờ mặc định là SAFE** khi thiếu thông tin. Một frame cần cảnh báo nếu có ít nhất một người DANGER.

## 5. Thiết lập thực nghiệm

### 5.1. Độ đo

| Độ đo | Ý nghĩa | Vì sao chọn |
|---|---|---|
| **F1 theo người** (chính) | Precision và recall của việc phán DANGER, tính cho từng người. Box dự đoán và box nhãn được ghép 1–1 theo IoU ≥ 0.5. Người bị detector bỏ sót hoặc ở frame không có vạch tính là bỏ sót | Dữ liệu mất cân bằng (16–37% người vi phạm), nên không dùng accuracy |
| F1 theo frame | "Frame này có cần cảnh báo không?" (frame UNKNOWN không tính) | Gần với cách hệ thống được dùng thực tế |
| `success@τ` của bộ dò vạch | Tỉ lệ frame mà cả L và E lệch tối đa không quá τ so với nhãn; bỏ cuộc tính là sai. v1 dùng τ = 25 px; v2 dùng τ = 2.5% bề rộng ảnh (27.2 px trên RailEye3D) | Đo trực tiếp chất lượng dò vạch; v2 dùng ngưỡng theo tỉ lệ để so được hai bộ dữ liệu |
| Khoảng tin cậy 95% | Bootstrap theo khối [13] 10 frame liên tiếp (2000 lần), so sánh cặp trên cùng frame | Các frame liền nhau trong video có tương quan |

### 5.2. Hai giai đoạn thực nghiệm

**Vì sao có hai giai đoạn.** Ở v1, các luật R/F/P/H được thiết kế từ phân tích lỗi, trong đó có xem ảnh Fels, và ngưỡng bộ dò vạch được chỉnh tay. Kết quả trên Fels vì vậy có thể lạc quan. v2 làm lại phần chọn tham số theo đúng quy trình train/val/test, khoá code rồi chấm Fels một lần. **Kết quả chính thức là của v2**; v1 được giữ để so sánh.

**v1 (giai đoạn phát triển):**
1. Đánh giá 7 phương pháp dò vạch bằng nhãn tự gán.
2. Tách lỗi theo module (bảng 2×2: box người đúng hay YOLO × vạch gán tay hay vạch tự dò).
3. Thiết kế R, F, P, H từ phân tích lỗi; ablation từng thành phần.
4. Thử detector lớn hơn (YOLO11n/s/m/l/x).

Mọi lựa chọn đều dựa trên Stockerau, theo quy tắc ghi trước khi chạy.

**v2 (kiểm chứng):**

| Bước | Làm gì | Dữ liệu |
|---|---|---|
| 1 | Dò lưới 63 tổ hợp ngưỡng bộ dò vạch: 7 phương pháp × 3 hệ số Canny {0.7, 1.0, 1.4} × 3 mức Hough {lỏng, mặc định, chặt}. Giữ top 5 trên train, chọn theo trung bình hai nguồn val | danger_zone train → danger_zone val + Stockerau |
| 2 | Train bộ dò vạch học được (YOLO11n-seg) | danger_zone |
| 3 | Chọn bộ dò vạch cho pipeline trong 3 ứng viên theo **F1 phát hiện vi phạm**; ablation cỡ detector và R/F/P/H | Stockerau |
| 4 | Ghi mã băm của code; chấm Fels **một lần** | Fels |
| 5 | Phân tích lỗi (không thay đổi phương pháp nữa) | Fels |
| 6 | Lặp lại bước 1 (phần val), 3, 4 với val Fels và test Stockerau | Đổi chiều |

### 5.3. Phễu chọn của hai bài toán con

| | Dò vạch | Phát hiện người |
|---|---|---|
| **Các phương án thử** | 7 phương pháp cổ điển + 1 học được (YOLO11n-seg); 63 tổ hợp ngưỡng | 5 cỡ YOLO11 (n/s/m/l/x); lưới `conf` 0.10–0.80 × imgsz 640/1280; dùng thẳng YOLO11n-pose làm detector; 4 cách lấy điểm chân |
| **Vòng lọc** | 3 ứng viên, mỗi ứng viên đi một đường: (a) dò lưới 63 tổ hợp trên danger_zone (v2); (b) chọn 1 trong 7 phương pháp với ngưỡng chỉnh tay (v1); (c) bộ dò học được duy nhất | Chọn lần lượt từng tham số: `conf`/imgsz, rồi cỡ detector, rồi cách lấy điểm chân |
| **Chọn cuối (trên Stockerau)** | So 3 ứng viên theo F1 phát hiện vi phạm: (a) và (b) hoà 0.963, chọn (a) theo quy tắc | YOLO11m, `conf` 0.50, imgsz 1280, tâm đáy box |
| **Có train không** | Có: chọn ngưỡng trên danger_zone, fine-tune YOLO11n-seg (đối chứng) | Không: trọng số COCO |
| **Kết quả** | Mục 6.2 | Mục 6.3 |

Chỉ (c) là **mô hình** theo nghĩa có trọng số được huấn luyện; (a) và (b) là thuật toán xử lý ảnh cộng với một bộ ngưỡng. Vì vậy báo cáo gọi chung là "bộ dò vạch".

### 5.4. Tham số cuối

| Thành phần | v1 | v2 |
|---|---|---|
| Bộ dò vạch | `hsv_canny_hough`; Canny 65/145 (ảnh xám), 35/110 (mặt nạ màu); Hough ngưỡng phiếu = cạnh ngắn/16, độ dài tối thiểu 0.10 × cạnh ngắn (chỉnh tay) | `lab_hough_ransac`; Canny ×1.4; Hough ngưỡng phiếu = cạnh ngắn/12, độ dài tối thiểu 0.13 × cạnh ngắn (chọn bằng dữ liệu) |
| Detector | YOLO11m, `conf` 0.50, imgsz 1280, NMS IoU 0.7 | như v1 |
| R / H | biên 0.5 × bề rộng (cố định từ trước) / κ = 0.507 (từ val) | như v1 |
| YOLO11n-seg (đối chứng) | — | Khởi tạo từ `yolo11n-seg.pt` (COCO); tối đa 100 epoch, dừng sớm (patience 30) ở epoch 72, tốt nhất ở epoch 42; imgsz 640, batch 16. Optimizer: `auto` của Ultralytics chọn **AdamW**, lr 0.002, momentum 0.9, weight decay 5e-4, warmup 3 epoch, lr giảm tuyến tính về 1% (lrf 0.01). Loss: CIoU + DFL cho box, BCE cho mask và lớp. Augmentation: mosaic (tắt 10 epoch cuối), lật ngang 0.5, HSV (0.015/0.7/0.4), tịnh tiến 0.1, scale 0.5, random erasing 0.4. Suy luận với `conf` 0.25 |

### 5.5. Môi trường

Windows 11, Intel Core i7-12650H, Python 3.11.7, ultralytics 8.4.215, OpenCV 4.14.0. Mọi số liệu trên RailEye3D chạy trên CPU (PyTorch 2.15). Riêng việc train YOLO11n-seg chạy trên GPU RTX 4050 (PyTorch 2.14.1 + CUDA 13.0, 17 phút).

## 6. Kết quả và thảo luận

### 6.1. Kết quả chính trên Fels

| Cấu hình | Precision | Recall | **F1** | TP / FP / FN |
|---|---|---|---|---|
| Gốc: YOLO11n + ngưỡng chỉnh tay | 0.842 | 0.527 | 0.649 | 203 / 38 / 182 |
| Gốc: YOLO11n + ngưỡng chọn trên Moscow | 0.796 | 0.475 | 0.595 | 183 / 47 / 202 |
| v1: YOLO11m + ngưỡng chỉnh tay + R + F + P + H *(dev-test)* | 0.963 | 0.667 | 0.788 | 257 / 10 / 128 |
| **v2: YOLO11m + ngưỡng chọn trên Moscow + R + F + P + H (kết quả chính thức)** | **0.971** | **0.613** | **0.752** | 236 / 7 / 149 |
| *Trần: box người đúng + vạch gán tay* | *1.000* | *0.875* | *0.934* | *337 / 0 / 48* |

| v2 so với | Chênh F1 | Khoảng tin cậy 95% |
|---|---|---|
| Gốc dùng cùng bộ dò vạch | +0.157 | +0.100 đến +0.211 |
| Gốc với ngưỡng chỉnh tay | **+0.103** | +0.045 đến +0.158 |
| v1 | −0.037 | −0.073 đến −0.004 |

**Theo frame:** v2 có precision 1.000, recall 0.895, F1 0.945; 16/273 frame UNKNOWN (hệ thống không bao giờ mặc định là SAFE). v1 có precision 1.000, recall 0.917. Cả hai **không có frame báo động sai**.

| | v1 (phát triển) | v2 (kiểm chứng) |
|---|---|---|
| Ngưỡng bộ dò vạch | Chỉnh tay | Chọn trên danger_zone + Stockerau |
| Bộ dò vạch trên Fels: dò đúng / bỏ cuộc | 0.601 / 8.4% | 0.487 / 14.7% |
| Độ tin cậy của con số | **Lạc quan** (Fels đã xem khi phát triển) | **Trung thực** (khoá code, chấm một lần) |

**Cách đọc đúng:**
- 0.752 là kết quả test chính thức.
- Hai cấu hình giống hệt nhau, chỉ khác ngưỡng bộ dò vạch, nên toàn bộ mức chênh 0.037 đến từ bộ dò vạch (mục 7.2).
- 0.788 cho thấy ngưỡng chỉnh tay hợp với ga ngoài trời hơn, nhưng con số này lạc quan vì Fels đã được xem. **Không được đổi lại sang ngưỡng v1** sau khi thấy kết quả test, vì như vậy là chọn theo tập test.
- Trần 0.934: ngay cả khi box và vạch đều đúng, 48 người vi phạm vẫn bị phán SAFE. Họ đứng sát vạch, và đây là vấn đề quy ước của nhãn chứ không phải lỗi phương pháp.

### 6.2. Dò vạch

#### 6.2.1. Bảy phương pháp cổ điển, ngưỡng chỉnh tay (v1)

Chấm bằng nhãn vạch tự gán, τ = 25 px.

| Phương pháp | Val: bỏ cuộc | Val: ≤ 25 px | Test: bỏ cuộc | Test: ≤ 25 px | Test: IoU vùng |
|---|---|---|---|---|---|
| **`hsv_canny_hough`** (được chọn) | **0%** | **89%** | 8.4% | 58% | **0.871** |
| `lab_canny_hough` | 0% | 73% | 8.4% | 60% | 0.864 |
| `hybrid_region_evidence` | 2.7% | 76% | 5.5% | 47% | 0.857 |
| `hsv_hough_cluster` | 10.8% | 57% | 20.9% | 15% | 0.605 |
| `lab_hough_cluster` | 8.1% | 78% | 26.7% | 13% | 0.525 |
| `hsv_hough_ransac` | 2.7% | 65% | 23.1% | 7% | 0.559 |
| `lab_hough_ransac` | 8.1% | 70% | 29.7% | 3% | 0.459 |

- **Bộ dò vạch hoặc rất chính xác, hoặc hỏng hẳn.** Khi dò được, sai số trung vị chỉ 1–2 px; khi hỏng thì lệch hàng trăm pixel hoặc bỏ cuộc.
- **Hỏng khi đông người:** ở frame từ 6 người trở lên, tỉ lệ bỏ cuộc là 29% (so với 3% ở frame 0–2 người). Hai kiểu hỏng: E bị kéo chéo theo viền người đứng hoặc quỳ sát cửa tàu, và bỏ cuộc khi có người đứng ngay trên mép.

#### 6.2.2. Dò lưới 63 tổ hợp trên danger_zone (v2)

| Tổ hợp | Train | Moscow val | Stockerau | Điểm val |
|---|---|---|---|---|
| **`lab_hough_ransac`, Canny ×1.4, Hough chặt** (được chọn) | 0.345 | 0.382 | 0.811 | **0.5963** |
| `hsv_hough_ransac`, Canny ×1.4, Hough mặc định | 0.351 | 0.327 | 0.865 | 0.5961 |
| *Ngưỡng chỉnh tay của v1 (hạng 39/63 trên train, không vào top 5)* | *0.286* | *0.291* | *0.946* | *(0.618)* |

- **Trên Moscow, mọi tổ hợp đều yếu** (tốt nhất 35%). Bộ dò vạch tìm vạch theo màu sơn, nên gần như không làm được với ranh giới dải tối (khoảng 2%).
- Cả 5 tổ hợp đứng đầu đều dùng ngưỡng Canny cao hơn mặc định. Tổ hợp được chọn thắng sát nút (chênh khoảng một ảnh).
- **Ngưỡng chỉnh tay bị loại ngay ở bước train**, theo quy tắc chỉ đưa top 5 trên train sang val. Số val của nó (dòng in nghiêng) được tính sau, ở mục 6.2.5, chỉ để báo cáo. Nếu được xét ở val, điểm val của nó (0.618) sẽ cao hơn tổ hợp được chọn (0.596), chủ yếu nhờ Stockerau. Nghĩa là chính bước lọc trên ga ngầm Moscow đã loại bộ ngưỡng hợp với ga ngoài trời; đây là một biểu hiện nữa của domain shift (mục 7.2).

#### 6.2.3. Bộ dò vạch học được (YOLO11n-seg)

| | Moscow val | Moscow test | Stockerau |
|---|---|---|---|
| `success@τ` | 0.673 | **0.828** | **0.000** |
| IoU vùng | 0.931 | 0.908 | 0 |

- **Trong cùng miền, model học được tốt hơn hẳn bộ dò cổ điển.**
- **Sang ga ngoài trời, nó không dò được vạch ở frame nào** trong 37 frame Stockerau. Mask chỉ có độ tin cậy 0.10–0.31 và nằm ở khe tối giữa mép sân ga và thân tàu.
- Bước chuyển từ mask ra vạch đã được kiểm tra riêng (mask đúng → 99–100%), nên đây là **domain shift của model**.

#### 6.2.4. Chọn 1 trong 3 ứng viên trên Stockerau

| Ứng viên bộ dò vạch | F1 Stockerau | TP / FP / FN |
|---|---|---|
| **(a) Cổ điển, ngưỡng chọn bằng dữ liệu** | **0.963** | 39 / 1 / 2 |
| (b) Cổ điển, ngưỡng chỉnh tay (v1) | 0.963 | 39 / 1 / 2 |
| (c) Học được | 0.950 | 38 / 1 / 3 |

(a) và (b) hoà, nên chọn (a) theo quy tắc đã khai báo (ưu tiên lựa chọn dựa trên nhiều dữ liệu hơn). **Stockerau không phân biệt được hai bộ ngưỡng.** Ablation giữ cấu trúc YOLO11m + R + F + P + H.

#### 6.2.5. Cổ điển hay học được? So sánh theo từng ga

**Câu hỏi:** giữa bộ dò vạch cổ điển và bộ dò vạch học được, cách nào cho kết quả cao hơn, và câu trả lời có thay đổi theo từng ga không? Độ đo: `success@τ` (L và E đều lệch không quá 2.5% bề rộng ảnh), tính riêng cho từng ga.

| Bộ dữ liệu | Ga | Loại ranh giới | Số ảnh | (a) | (b) | (c) | Tốt nhất |
|---|---|---|---|---|---|---|---|
| danger_zone val | Kievskaya | đổi màu đá | 28 | 0.321 | 0.214 | **0.357** | (c), sát nút |
| danger_zone val | Sretensky_boulevard | sơn vàng | 27 | 0.444 | 0.370 | **1.000** | (c) |
| danger_zone test | Avtozavodskaya | sơn vàng | 25 | 0.000 | 0.000 | **1.000** | (c) |
| danger_zone test | Teatralnaya | dải sáng / dải tối | 33 | 0.000 | 0.000 | **0.697** | (c) |
| RailEye3D val | Stockerau | sơn trắng | 37 | 0.811 | **0.946** | 0.000 | (b) |
| RailEye3D test | Fels | sơn vàng | 273 | 0.487 | **0.601** | 0.000 | (b) |

**Dò vạch trên danger_zone theo quy trình train / val / test** (chia theo ga; số ảnh dò đúng / số ảnh có nhãn tin cậy):

| Phần | Số ga | (a) | (b) | (c) |
|---|---|---|---|---|
| Train | 10 | 0.345 (116/336) | 0.286 (96/336) | 0.988 (332/336) |
| Val | 2 | 0.382 (21/55) | 0.291 (16/55) | 0.673 (37/55) |
| **Test** | **2** | **0.000 (0/58)** | **0.000 (0/58)** | **0.828 (48/58)** |

| F1 phát hiện vi phạm (YOLO11m + R + F + P + H) | (a) | (b) | (c) |
|---|---|---|---|
| Stockerau | 0.963 | 0.963 | 0.950 |
| Fels | 0.752 | **0.788** | 0.764 |

- **Không có cách nào tốt nhất ở mọi ga.**
  - Ở **ga ngầm Moscow** (cùng miền với dữ liệu train), bộ dò học được thắng ở cả 4 ga, gồm hai ga test chưa dùng để chọn gì: 1.000 và 0.697, trong khi bộ dò cổ điển gần như không dò đúng ảnh nào.
  - Ở **ga ngoài trời RailEye3D**, bộ dò học được không dò đúng frame nào; bộ dò cổ điển thắng.
- Số liệu train chỉ để tham khảo: (c) được train trên các ga này, còn (a) được giữ vào top 5 dựa trên chúng. Bộ dò học được giảm từ 0.988 (train) xuống 0.673–0.828 (val/test) nhưng vẫn cao, nghĩa là nó tổng quát tốt sang **ga ngầm mới**.
- **Vì sao bộ dò cổ điển thua ở Moscow:** nó tìm vạch theo màu sơn và cạnh thẳng dài. Ở ga ngầm, ranh giới có khi là dải tối hoặc đổi màu đá; ảnh quay bằng điện thoại cầm tay nên góc nhìn và bố cục thay đổi theo từng video. Ngay cả ở Avtozavodskaya (sơn vàng), bộ dò cổ điển bỏ cuộc ở 80–88% ảnh.
- **Vì sao bộ dò học được thua ở RailEye3D:** nó chỉ học từ ga ngầm. Ở ga ngoài trời, camera gắn trên thân tàu nhìn dọc sân ga, và mask của nó rơi vào khe tối giữa mép sân ga và thân tàu (mục 6.2.3).
- **Giữa hai bộ ngưỡng cổ điển:** ngưỡng chọn trên Moscow thắng ở hai ga val Moscow (nơi nó được chọn), nhưng ngưỡng chỉnh tay thắng ở cả hai ga ngoài trời.
- **F1 phát hiện vi phạm chênh ít hơn độ chính xác của vạch,** nhờ luật F: khi không tìm được vạch đầy đủ, hệ thống vẫn dò riêng L để phán. Với (c), gần như mọi frame của RailEye3D đều đi qua F (Fels: chỉ 8/273 frame có vùng từ mask), nên F1 0.764 thực chất là F1 của luật F.
- **Trả lời câu hỏi:** cách nào cho kết quả cao hơn **tuỳ vào ga**, cụ thể là ga đó có giống dữ liệu dùng để train hoặc chọn tham số hay không. Muốn chọn đúng cho một loại ga, cần một tập val **cùng loại ga** đó. Đây cũng là lý do hệ thống cuối dùng bộ dò cổ điển: dữ liệu học được duy nhất (Moscow) khác miền với ga đích (ngoài trời).

*Các bảng này chỉ để báo cáo, không dùng để chọn hay đổi cấu hình (khai báo trước trong `DECISIONS.txt`). Hai ga test Moscow được dùng lần đầu ở đây. Ngưỡng chỉnh tay (b) được đặt khi viết bộ dò vạch, có xem một số ảnh Moscow (trong đó có Kievskaya), nên (b) trên Moscow có thể lạc quan. Bảng theo ga không gồm ga train của danger_zone vì (c) đã được train trên đó. Code: [station_compare.py](../railguard/station_compare.py).*

#### 6.2.6. Tiền xử lý: CLAHE và gamma

M1 được áp lên ảnh đưa vào bộ dò vạch (cả bước dò chính lẫn luật F); YOLO11m vẫn nhận ảnh gốc. Ngưỡng bộ dò vạch giữ nguyên, không chọn lại. Quy tắc khai báo trước trong `DECISIONS.txt`: chỉ báo cáo, chỉ chạy trên Stockerau, cấu hình cuối giữ ảnh gốc dù kết quả thế nào (test v2 đã chốt).

| Tiền xử lý | (a) v2: dò vạch đúng | (a) v2: F1 | (b) v1: dò vạch đúng | (b) v1: F1 |
|---|---|---|---|---|
| **Ảnh gốc (cấu hình cuối)** | 0.811 (30/37) | **0.963** | **0.946** (35/37) | **0.963** |
| CLAHE (clip 2.0, lưới 8×8, kênh L) | **0.892** (33/37) | 0.937 | 0.703 (26/37) | 0.923 |
| Gamma 1.4 (làm sáng) | 0.703 (26/37) | 0.963 | 0.838 (31/37) | 0.950 |
| Gamma 0.7 (làm tối) | **0.892** (33/37) | 0.963 | 0.622 (23/37) | 0.950 |

*Dò vạch đúng: `success@τ` với τ = 2.5% bề rộng ảnh. F1: phát hiện vi phạm theo người, pipeline YOLO11m + R + F + P + H. Với ảnh gốc, các con số khớp với mục 6.2.4 và 6.2.5.*

- **Không biến thể nào cho F1 cao hơn ảnh gốc.** Đây là cơ sở định lượng cho việc giữ ảnh gốc.
- **Với ngưỡng v1** (chỉnh tay trên ảnh gốc), mọi phép M1 đều làm bộ dò vạch kém đi rõ rệt (mất 4 đến 12 frame): ngưỡng được đặt cho ảnh gốc, nên đổi ảnh đầu vào thì ngưỡng không còn hợp.
- **Với ngưỡng v2**, CLAHE và gamma 0.7 dò đúng thêm 3 frame nhưng F1 không tăng. Với CLAHE, F1 còn giảm vì ở frame 90 và 120, E bị đặt lệch vào trong sân ga, và luật R loại nhầm 2 người vi phạm thật. Đây đúng là kiểu lỗi phân tích ở mục 7.1.
- **Giới hạn:** Stockerau chỉ có 37 frame và 41 người vi phạm; mỗi người tương đương khoảng 0.013 F1. Các chênh lệch trên chỉ là vài frame hoặc vài người, chưa đủ để kết luận chắc chắn. Code: [preprocess_eval.py](../railguard/preprocess_eval.py).

### 6.3. Phát hiện người

#### 6.3.1. Chọn `conf` và imgsz

Giai đoạn đầu (YOLO11n, bộ dò vạch `hybrid_region_evidence`, chưa có R/F/P/H) quét `conf` từ 0.10 đến 0.80 và imgsz 640/1280 trên Stockerau ([RESULTS_PHASE1.md](RESULTS_PHASE1.md)):
- Chọn **`conf` 0.50, imgsz 1280** (F1 val 0.935, so với 0.923 ở `conf` mặc định 0.25). So với mặc định, cấu hình này chỉ hơn 1 TP và bớt 1 FP.
- **Dùng thẳng YOLO11n-pose làm detector** thì detector chỉ bắt được 18% số người (F1 val 0.136), nên **bị loại**; pose chỉ dùng để lấy mắt cá chân.

#### 6.3.2. Cỡ detector: kết quả âm

| Detector | F1 val (vạch gán tay) | Recall của detector (test) | Box thừa (test) | F1 test (cấu hình đầy đủ, v1) |
|---|---|---|---|---|
| YOLO11n | 0.962 | 0.794 | 62 | 0.746 |
| YOLO11s | 0.950 | 0.818 | 110 | 0.776 |
| **YOLO11m** (được chọn) | **0.963** | 0.842 | 125 | **0.788** |
| YOLO11l | 0.938 | 0.837 | 132 | 0.781 |
| YOLO11x | 0.963 | 0.843 | 150 | 0.764 |

- Cỡ detector được chọn bằng F1 trên Stockerau **với vạch gán tay**, để tách riêng chất lượng detector khỏi lỗi dò vạch. YOLO11m hoà với YOLO11x, nên lấy model nhỏ hơn. YOLO11m thắng YOLO11n chỉ nhờ hơn 1 người.
- **Từ YOLO11m lên x, detector không bắt thêm người nào, chỉ bắt thêm bóng phản chiếu** (box thừa 125 → 150). Người bị bỏ sót là **người bị che nặng**:

| Độ che khuất | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Người vi phạm | 208 | 57 | 65 | 48 | 7 |
| Bị YOLO11m bỏ sót | 1 | 1 | 18 | **41** | **7** |

YOLO11m và YOLO11x bỏ sót **65 người trùng nhau**. Tăng cỡ model không thay đổi được điều này.

#### 6.3.3. Điểm chân: tâm đáy box hay mắt cá

Ở giai đoạn đầu (YOLO11n, chưa có R/F/P/H), mắt cá chân không hơn tâm đáy box (Fels 0.693 so với 0.694). Phép so sánh được chạy lại trên **pipeline cuối v2** với YOLO11m-Pose, theo quy tắc khai báo trước: chọn theo F1 trên Stockerau, hoà thì giữ tâm đáy box.

| Điểm chân | F1 Stockerau (val) | P Fels | R Fels | **F1 Fels** | Δ F1 Fels so với box (CI 95%) |
|---|---|---|---|---|---|
| **Tâm đáy box YOLO11m (cấu hình cuối)** | 0.963 | 0.971 | 0.613 | 0.752 | — |
| Box từ YOLO11m-Pose + YOLO11m, tâm đáy box (đối chứng) | 0.963 | 0.957 | 0.634 | 0.763 | +0.011 (−0.003 đến +0.028) |
| Mắt cá (độ tin cậy ≥ 0.35), thiếu thì dùng tâm đáy box | 0.963 | 0.955 | 0.655 | 0.777 | +0.025 (+0.007 đến +0.046) |
| Mắt cá, thiếu thì UNKNOWN | 0.962 | 0.987 | 0.608 | 0.752 | +0.001 (−0.022 đến +0.028) |

- **Stockerau không phân biệt được** (hoà 0.963), nên cấu hình cuối **giữ tâm đáy box**.
- **Trên Fels, mắt cá (thiếu thì dùng box) hơn +0.025 F1**, khoảng tin cậy không chứa 0: khoảng một nửa nhờ pose tìm thêm người, một nửa nhờ vị trí mắt cá chính xác hơn. Vì là kết quả test nên chỉ được ghi nhận như một hướng phát triển.
- Khi đã loại được bóng phản chiếu và dò vạch tốt hơn, sai số vị trí bàn chân mới trở thành nguồn lỗi đáng kể; điều này giải thích vì sao kết luận khác với giai đoạn đầu.

### 6.4. Lỗi nằm ở module nào? (bảng 2×2, Fels, YOLO11n)

| | Vạch gán tay | Vạch tự dò |
|---|---|---|
| **Box người đúng** | 0.934 | 0.817 |
| **YOLO11n** | 0.743 | 0.649 |

- **Detector làm mất 0.17–0.19 F1**, gấp 2–4 lần phần mất do bộ dò vạch (0.05–0.12).
- Ô "box người đúng + vạch gán tay" là trần của bài toán (0.934, mục 6.1).

### 6.5. Ablation các luật R, F, P, H (Fels)

| Cấu hình | F1 v1 | FP v1 | F1 v2 | FP v2 |
|---|---|---|---|---|
| YOLO11n + bộ dò vạch (gốc) | 0.649 | 38 | 0.595 | 47 |
| YOLO11m + bộ dò vạch | 0.653 | 63 | 0.601 | 67 |
| + R | 0.705 | 8 | 0.621 | 8 |
| + R + F | 0.749 | 19 | 0.716 | 26 |
| + R + F + P | 0.755 | 39 | 0.710 | 44 |
| **+ R + F + P + H (cuối)** | **0.788** | **10** | **0.752** | **7** |

*v1: bộ dò vạch `hsv_canny_hough` ngưỡng chỉnh tay; v2: `lab_hough_ransac` ngưỡng chọn bằng dữ liệu. Trên Fels, frame không có vạch của v2 giảm 40 → 8 khi thêm F và còn 4 khi thêm cả P.*

- **R** tăng precision mạnh nhất: với vạch gán tay, FP giảm 80 → 9 mà recall không đổi. Phần lớn báo động sai là bóng phản chiếu.
- **F** tăng recall mạnh nhất: ở v1, frame không có vạch giảm 23 → 7.
- **P** chỉ có lợi khi đi cùng F; dùng một mình thì làm hại, vì xoá luôn bằng chứng của mép sân ga. Thêm P làm FP tăng (bộ dò L tìm được vạch ở nhiều frame hơn, kéo theo nhiều bóng phản chiếu trong frame chỉ có L), và H xử lý đúng phần này.
- **H** loại 29/32 bóng phản chiếu còn lại trong frame chỉ có L, không mất TP nào: +0.034 F1 ở v1 (khoảng tin cậy 95%: +0.021 đến +0.049). Kết quả gần như không đổi khi κ thay đổi trong khoảng 0.40–0.60.
- **Cả bốn luật cùng hướng với hai bộ ngưỡng:** so với gốc dùng cùng bộ dò vạch, +0.140 (v1) và +0.157 (v2).

![Hình 4](figures/ablation_f1.png)

*Hình 4. F1 trên Fels khi lần lượt thêm từng luật, với hai bộ ngưỡng bộ dò vạch. Hai đường đi song song: các luật có tác dụng như nhau với cả hai bộ ngưỡng, khoảng cách giữa hai đường đến từ bộ dò vạch.*

### 6.6. Kiểm tra đổi chiều (val Fels, test Stockerau)

Lặp lại quy trình v2 với hai ga đổi vai trò. Đây là kiểm tra độ ổn định, không phải test mù.

| | Lượt chính (val Stockerau → test Fels) | Đổi chiều (val Fels → test Stockerau) |
|---|---|---|
| Ứng viên (a) (chọn lại trên danger_zone val + ga val) | `lab_hough_ransac` ×1.4 chặt | `hsv_canny_hough` ×1.4 chặt |
| F1 trên ga val: (a) / (b) / (c) | 0.963 / 0.963 / 0.950 | 0.776 / **0.788** / 0.764 |
| Bộ dò vạch được chọn | (a) (do hoà) | **(b) ngưỡng chỉnh tay của v1** |
| Detector được chọn (F1 ga val, vạch gán tay) | YOLO11m (0.963, hoà YOLO11x) | **YOLO11n** (0.743; s 0.733, m 0.735, l 0.723, x 0.714) |
| Cấu hình cuối | YOLO11m + (a) + R + F + P + H | YOLO11n + (b) + R + F + P + H |
| F1 trên ga test | **0.752** | **0.949** |
| So với gốc dùng cùng bộ dò vạch | +0.157 | −0.013 (khoảng tin cậy −0.039 đến 0.000) |

- **Khi val là ga khó và đông người (Fels), quy trình tự chọn ngưỡng chỉnh tay của v1.** Như vậy kết luận của v1 và v2 thống nhất: ngưỡng chỉnh tay hợp với ga ngoài trời hơn, và một val cùng miền đủ khó sẽ nhận ra điều đó.
- **Cỡ detector không ổn định giữa hai chiều:** chọn trên Stockerau thì được YOLO11m, chọn trên Fels thì được YOLO11n. Chênh lệch giữa các cỡ trên cả hai ga đều nhỏ (dưới 0.03 F1), nên lựa chọn cỡ detector **không có bằng chứng mạnh**; điều này khớp với mục 6.3.2: cỡ model lớn hơn không giải quyết được người bị che.
- **Stockerau quá dễ để làm test** (cấu hình gốc đã đạt 0.962). Chiều này chỉ cho thấy các luật R/F/P/H không gây hại đáng kể trên ga dễ (chênh một người).
- Theo protocol, mỗi chiều **chỉ chấm cấu hình được chọn** trên ga test; các ứng viên khác không được chấm test ở chiều đó.

## 7. Phân tích lỗi trên Fels

### 7.1. Lỗi theo nguyên nhân

| Bỏ sót (FN) | v2 | v1 | Báo động sai (FP) | v2 | v1 |
|---|---|---|---|---|---|
| Detector bỏ sót (người bị che khuất) | 63 | 66 | Box thừa, frame có E | 3 | 4 |
| Phán SAFE (đứng sát vạch hoặc vạch lệch) | 42 | 39 | Box thừa, frame chỉ có L | 3 | 3 |
| **R loại nhầm người thật (E dò sai)** | **25** | **10** | Người an toàn bị phán DANGER | 1 | 3 |
| Frame không có vạch | 18 | 12 | | | |
| Chân nằm ngoài ảnh | 1 | 1 | | | |
| **Tổng** | **149** | **128** | **Tổng** | **7** | **10** |

- **Ở cả hai phiên bản, detector bỏ sót người bị che là nguồn lỗi lớn nhất,** tiếp theo là người đứng sát vạch.
- **v2 bắt được ít hơn v1 21 người vi phạm:** 15 người do R loại nhầm và 6 người ở frame không có vạch. Detector và phần phán quyết gần như không đổi.
- **R loại nhầm người thật** khi bộ dò vạch đặt E lệch vào trong sân ga (thường do người quỳ hoặc cúi sát cửa tàu che mép thật): chân người thật khi đó nằm "bên kia E" nên bị coi là bóng phản chiếu. Đây là cái giá của R: khi E đúng, R chỉ loại bóng; khi E sai, R khuếch đại lỗi của bộ dò vạch. H không loại nhầm người nào.

### 7.2. Vì sao ngưỡng chọn trên Moscow kém hơn trên Fels

| | Ngưỡng chỉnh tay đúng | Ngưỡng chỉnh tay sai |
|---|---|---|
| **Ngưỡng Moscow đúng** | 111 frame | 22 frame |
| **Ngưỡng Moscow sai** | **53 frame** | 87 frame |

| Số người trong frame | Số frame | Dò đúng (Moscow / chỉnh tay) | Bỏ cuộc (Moscow / chỉnh tay) |
|---|---|---|---|
| 0–2 | 58 | 0.67 / 0.74 | 6.9% / 3.4% |
| 3–5 | 191 | 0.46 / 0.59 | 14.1% / 7.3% |
| 6 trở lên | 24 | 0.25 / 0.33 | 37.5% / 29.2% |

Ngưỡng Canny cao hơn và Hough chặt hơn đòi hỏi đoạn cạnh dài và rõ.
- Ở Moscow, ranh giới dài, tương phản cao và ít bị che, nên ngưỡng cao lọc được nhiễu.
- Ở Fels, mép sân ga bị người che thành từng đoạn ngắn, nên ngưỡng cao làm mất bằng chứng: bộ dò vạch bỏ cuộc, hoặc đặt E lệch vào sân ga, khiến R loại nhầm người thật.

### 7.3. Ví dụ

| Loại | Frame | Mô tả |
|---|---|---|
| Đúng | 1785, 3345 | Mọi người vi phạm được phát hiện, không có báo động sai |
| Lỗi một phần | 1590, 1605 | Đông người: phát hiện được một số người vi phạm, bỏ sót người bị che |
| Sai hẳn | 3510 | 6 người che kín mép: không dò được vạch, frame UNKNOWN (không báo SAFE) |
| Sai hẳn | 3825 | Người quỳ ở mép: E bị kéo lệch, R loại nhầm cả hai người thật nên frame thành UNKNOWN (v2); v1 dùng F và phán 2 người DANGER |
| v2 tốt hơn v1 | 4065 | v2 dò được E nên R loại bóng phản chiếu; v1 phải dùng F và để lọt bóng |

![Hình 5](figures/raileye3d/failure_cases.jpg)

*Hình 5. Ví dụ đúng, sai một phần và sai hẳn trên Fels (v2). Đỏ: DANGER, xanh lá: SAFE, xám: UNKNOWN, khung xám nét đứt: bị R loại là bóng phản chiếu, chấm tím: điểm chân.*

Ảnh gốc của các ví dụ: `outputs/real_eval/g4/renders/`; các frame này cũng có trong demo (mục 8).

## 8. Demo

```powershell
.\.venv\Scripts\python.exe -m railguard demo          # http://127.0.0.1:8502/
```

- **Luồng:** tải ảnh lên (hoặc chọn ảnh mẫu) → chọn phía đường ray → bấm **Phân tích**, khoảng 1–2 s mỗi ảnh trên CPU.
- **Trang hiển thị:**
  - kết luận của frame;
  - ảnh kết quả của **cấu hình cuối v2**, đặt cạnh **cấu hình gốc** hoặc **cấu hình cuối v1** (tuỳ chọn);
  - các bước trung gian kèm thời gian (số box, dò được vạch hay phải dùng F, số bóng phản chiếu bị R/H loại);
  - kết luận cho từng người.
- **Tám ảnh mẫu** minh hoạ từng thành phần và từng kiểu lỗi ở mục 7.3, kèm số người vi phạm theo nhãn.
- **Demo chạy đúng code của báo cáo:** `railguard demo --check` chạy lại cả YOLO trên 310 frame và **khớp với kết quả test ở 310/310 frame**.

## 9. Kết luận, hạn chế và hướng phát triển

### 9.1. Kết luận

- Hệ thống phát hiện người vượt vạch từ một ảnh đạt **F1 0.752** trên ga test theo protocol kiểm chứng (v2), **hơn cấu hình gốc +0.103**, và không có báo động sai ở mức frame. Trong giai đoạn phát triển (v1), cùng các thành phần với ngưỡng chỉnh tay đạt 0.788, nhưng con số này lạc quan.
- **Nhãn vạch tự gán** cho phép tách lỗi theo module: **detector bỏ sót người bị che** là nút thắt lớn nhất, và model lớn hơn không khắc phục được.
- **Bốn luật hình học chỉ dùng một ảnh** (R, F, P, H), mỗi luật nhắm vào một nguồn lỗi đã đo được, cải thiện F1 **+0.14 đến +0.16** với cả hai bộ ngưỡng.
- **Domain shift là giới hạn chính khi dùng dữ liệu từ ga khác loại:**
  - model học được tốt trong cùng miền nhưng thất bại khi chuyển miền;
  - bộ dò vạch dựa trên màu sơn vẫn hoạt động, nhưng ngưỡng của nó phải được chọn trên dữ liệu cùng miền;
  - một val cùng miền và đủ khó (Fels) đã chọn đúng ngưỡng; một val dễ (Stockerau) thì không phân biệt được.

### 9.2. Hạn chế

1. **Chỉ có hai ga RailEye3D có ảnh.** Kết luận end-to-end chỉ đại diện cho hai cảnh.
2. **Fels không hoàn toàn mù:** nó đã được xem khi thiết kế R/F/P/H. Ở v2 không tham số nào được chọn trên Fels, nhưng phần thiết kế vẫn chịu ảnh hưởng.
3. **Stockerau nhỏ và dễ** (41 người vi phạm), nên nhiều lựa chọn được quyết định bởi quy tắc hoà: (a) với (b), YOLO11m với YOLO11x, các cách lấy điểm chân. Khi đổi chiều (chọn trên Fels), cỡ detector được chọn đổi thành YOLO11n (mục 6.6).
4. **danger_zone khác miền** (ga ngầm, camera cầm tay); nhãn vạch là nhãn suy ra từ polygon. Một số ảnh Moscow đã được dùng khi viết bộ dò vạch, nên kết quả của ngưỡng chỉnh tay trên Moscow (mục 6.2.5) có thể lạc quan.
5. **Bước chọn lại ở v2 chỉ áp dụng cho tham số số.** Cấu trúc các luật của bộ dò vạch vẫn do người viết thiết kế trên vài ảnh.
6. **Nhãn vạch do một người gán;** chưa đo sai số giữa hai lần gán.
7. **Trần 0.934:** 48 người đứng sát vạch được nhãn tính là vi phạm. Quy ước của nhãn chưa xác định được, và chọn dung sai trên test sẽ là rò rỉ dữ liệu.
8. **Tiền xử lý toàn ảnh mới được kiểm tra sơ bộ:** CLAHE và gamma chỉ được thử trên Stockerau (37 frame) với ngưỡng giữ nguyên, chưa chọn lại ngưỡng cho ảnh đã tiền xử lý; nén chói và exposure fusion chưa được thử (mục 6.2.6).
9. **Prototype học thuật,** đo trên CPU; không dùng cho hệ thống an toàn thực tế.

### 9.3. Hướng phát triển

1. **Xin ảnh 4 ga RailEye3D chưa dùng** (Hausleiten, Absdorf-Hippersdorf, Kirchberg am Wagram, Etsdorf-Straß: 1558 frame, 7043 người; annotation đã có). Có ảnh thì vừa có val cùng miền đủ khó, vừa có test mù thật sự.
2. **Người bị che khuất:** fine-tune detector trên các ga RailEye3D khác, hoặc phát hiện phần nhìn thấy được như đầu và vai rồi suy ra vị trí chân.
3. **Làm R bền hơn khi E sai,** ví dụ chỉ áp R khi E có đủ bằng chứng.
4. **Bộ dò vạch học được cùng miền:** fine-tune YOLO-seg trên ảnh RailEye3D có nhãn vùng.
5. **Điểm chân bằng mắt cá** (YOLO11m-Pose, thiếu thì dùng box): +0.025 F1 trên Fels (mục 6.3.3); cần một val khó hơn Stockerau để chọn một cách hợp lệ.
6. **Đưa tiền xử lý vào lưới chọn ngưỡng:** trên Stockerau, CLAHE giúp bộ dò v2 dò đúng 0.811 → 0.892 (mục 6.2.6); cần chọn tiền xử lý cùng lúc với ngưỡng thì mới đánh giá công bằng.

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

[14] Roboflow Universe. *Metro Detection* (bộ dữ liệu, xuất ngày 14/11/2026, 640 ảnh, nhãn polygon "danger-zone"). Giấy phép CC BY 4.0. https://universe.roboflow.com

[15] G. Bradski. *The OpenCV Library.* Dr. Dobb's Journal of Software Tools, 2000.

[16] R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004.

[17] D. Hoiem, A. A. Efros, M. Hebert. *Putting Objects in Perspective.* CVPR, 2006.

[18] R. C. Gonzalez, R. E. Woods. *Digital Image Processing*, 4th ed. Pearson, 2018.

## Phụ lục: tái lập

```powershell
# v1: đánh giá bộ dò vạch, bảng 2x2, ablation, detector lớn hơn
.\.venv\Scripts\python.exe -m railguard eval-lines --method all --jobs 4 --out outputs/real_eval/line_eval
.\.venv\Scripts\python.exe -m railguard eval-factorial --boundary-method hsv_canny_hough --out outputs/real_eval/factorial_test_hsv_canny_hough
.\.venv\Scripts\python.exe -m railguard ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --jobs 4 --out outputs/real_eval/ablation_v3

# v2: chọn ngưỡng, bộ dò học được, chọn cấu hình, test một lần, phân tích lỗi, đổi chiều
.\.venv\Scripts\python.exe -m railguard m2-select --jobs 12
.\.venv\Scripts\python.exe -m railguard seg-m2 export
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 train --device 0
.\.venv-gpu\Scripts\python.exe -m railguard seg-m2 eval --device 0
.\.venv\Scripts\python.exe -m railguard g2 --jobs 12
.\.venv\Scripts\python.exe -m railguard g3 --jobs 12
.\.venv\Scripts\python.exe -m railguard g4 --jobs 12
.\.venv\Scripts\python.exe -m railguard g5-swap --jobs 12
.\.venv\Scripts\python.exe -m railguard.footpoint_eval   # mục 6.3.3: tâm đáy box hay mắt cá
.\.venv\Scripts\python.exe -m railguard.station_compare  # mục 6.2.5: cổ điển hay học được, theo từng ga
.\.venv\Scripts\python.exe -m railguard.preprocess_eval  # mục 6.2.6: CLAHE, gamma trên Stockerau

# hình trong báo cáo (cần dữ liệu RailEye3D và outputs/ trên máy)
.\.venv\Scripts\python.exe scripts/make_report_figures.py

# demo (v2, so sánh với v1 hoặc gốc); --check để so với kết quả test
.\.venv\Scripts\python.exe -m railguard demo
```

Kết quả nằm trong `outputs/real_eval/`. Thư mục `outputs/` và `data/` không được commit.
