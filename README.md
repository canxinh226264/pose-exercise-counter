# Nhận diện và đếm động tác tập bằng MediaPipe

Chương trình [exercise_counter.py](exercise_counter.py) dùng webcam hoặc file video để nhận biết **5 động tác tập** rồi tự đếm số lần (rep). Không cần chọn trước bài tập: chương trình tự nhận ra bạn đang tập gì. Chương trình hoạt động cả khi bạn **quay mặt vào camera** lẫn khi **đứng ngang so với camera**. Ở mọi hướng, **đủ 33 landmark và 35 đường nối** vẫn được vẽ lên màn hình.

| Động tác | Khóa trong `labels.csv` | Thế nào là 1 rep | Đã thử với |
|---|---|---|---|
| Chống đẩy (push-up) | `pushup` | Hạ người xuống rồi duỗi tay lên | Video người thật và giả lập |
| Squat | `squat` | Hạ hông xuống rồi đứng thẳng | Video người thật và giả lập |
| Nhảy dang tay chân (jumping jack) | `jack` | Dang chân và giơ hai tay qua đầu, rồi khép lại | **Mới chỉ giả lập** |
| Nâng cao đùi (high knees) | `highknee` | Mỗi lần nâng một đùi lên cao, tính cả hai chân | Video người thật và giả lập |
| Gập bụng (sit-up) | `situp` | Nằm ngửa co gối, ngồi dậy rồi nằm xuống | Video người thật và giả lập |

## Mục lục

1. [Cài đặt và chạy](#1-cài-đặt-và-chạy)
2. [Đọc thông tin trên màn hình](#2-đọc-thông-tin-trên-màn-hình)
3. [Nguyên tắc hoạt động](#3-nguyên-tắc-hoạt-động)
4. [Luồng hoạt động](#4-luồng-hoạt-động)
5. [Thuật toán chi tiết](#5-thuật-toán-chi-tiết)
6. [Giải thích từng dòng code](#6-giải-thích-từng-dòng-code)
7. [Tinh chỉnh tham số](#7-tinh-chỉnh-tham-số)
8. [Kiểm thử và giới hạn](#8-kiểm-thử-và-giới-hạn)

---

## 1. Cài đặt và chạy

Đã chạy thử với Python 3.14, `mediapipe` 1.1.1, `opencv-python` 5.0 và `numpy` 2.5.

```bash
pip install mediapipe opencv-python numpy
```

Chạy với webcam mặc định:

```bash
python exercise_counter.py
```

### Chế độ xem trên video

Thay vì webcam, chương trình có thể phân tích một file video có sẵn:

```bash
python exercise_counter.py --video test_videos/pushup_side_32308.mp4
```

Chỉ gõ `--video` mà không kèm đường dẫn thì chương trình mở hộp thoại để chọn file (mặc định mở thư mục [test_videos](test_videos)). Video được phát **đúng tốc độ thật**; thời gian dùng để đếm rep lấy theo số khung hình của video, nên kết quả không phụ thuộc máy nhanh hay chậm. Hết video, khung hình cuối và số rep được giữ trên màn hình cho đến khi bạn phát lại hoặc thoát.

Phím tắt trong chế độ video: **Space** tạm dừng / chạy tiếp, **R** phát lại từ đầu (bộ đếm về 0), **Q** hoặc **ESC** thoát. Thanh dưới đáy khung hình cho biết thời gian đã phát, tổng thời lượng và trạng thái.

Thư mục [test_videos](test_videos) có sẵn 8 video ngắn (9–22 giây, nguồn [Mixkit](https://mixkit.co/free-stock-video/), giấy phép miễn phí) để thử:

| File | Nội dung | Rep thật |
|---|---|---|
| `pushup_side_32308.mp4` | Push-up, camera đặt ngang | 5 push-up |
| `pushup_front_24309.mp4` | Push-up, camera đặt chính diện | 5 push-up |
| `squat_front_752.mp4` | Squat kèm ném bóng, camera chính diện | 2 squat |
| `squat_side_21273.mp4` | Squat, camera chéo/ngang, có đoạn cận cảnh mất cổ chân | 1 squat |
| `highknee_indoor_48633.mp4` | Nâng cao đùi trong nhà, chính diện hơi chéo, nhịp nhanh | 21 nâng đùi |
| `highknee_track_583.mp4` | Nâng cao đùi ngoài sân, nhìn ngang, ngược sáng, quay chậm | 3 nâng đùi |
| `situp_side_4591.mp4` | Gập bụng, nhìn từ bên hông | 2 gập bụng |
| `jack_outdoor_48814.mp4` | Dang tay chân **ngược kiểu** (tay giơ khi chân khép), không thấy cổ chân | 0 (không phải jumping jack chuẩn) |

### Các tùy chọn

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--video [PATH]` | Chế độ video: phân tích file video. Bỏ trống `PATH` thì chọn file bằng hộp thoại | tắt (dùng webcam) |
| `--speed` | Tốc độ phát video: `1` = thời gian thực, `2` = nhanh gấp đôi, `0` = nhanh nhất máy chạy được | `1` |
| `--source` | Số thứ tự camera (`0`, `1`, ...) hoặc đường dẫn file video | `0` |
| `--model` | Đường dẫn file model `.task` (thiếu thì tự tải về) | `pose_landmarker_full.task` |
| `--no-mirror` | Không lật ảnh webcam như gương | tắt |

Phím tắt với webcam: **Q** hoặc **ESC** để thoát, **R** để đặt lại bộ đếm.

**Đặt camera sao cho toàn thân nằm trong khung hình:**

- **Squat:** cần thấy cả đầu gối và cổ chân, cách camera khoảng 2–3 m. Nếu thiếu chân, màn hình báo `NEED FULL BODY` và không đếm squat. Riêng khi đang hạ xuống dở một rep mà cổ chân ra khỏi khung, rep đó vẫn được theo dõi tiếp nếu còn thấy đầu gối.
- **Push-up:** đặt camera thấp, ngang tầm vai hoặc thấp hơn một chút. Đừng đặt laptop trên bàn cao rồi nhìn thẳng xuống sàn.
- **Nhảy dang tay chân:** nên quay mặt vào camera, đứng đủ xa để tay giơ lên vẫn nằm trong khung hình.
- **Nâng cao đùi:** hướng nào cũng được, cần thấy cả hai bàn chân.
- **Gập bụng:** đặt camera thấp và nhìn **từ bên hông**. Phải co gối; nằm duỗi thẳng chân thì không nhận ra.

---

## 2. Đọc thông tin trên màn hình

| Thành phần | Ý nghĩa |
|---|---|
| `SQUAT`, `PUSH-UP`, `JUMPING JACK`, `HIGH KNEES`, `SIT-UP` (xanh lá) | Đang thực hiện động tác, hoặc vừa hoàn thành một rep trong 3 giây qua |
| `STANDING - READY`, `PLANK - READY`, `ON FLOOR - READY` (vàng) | Đúng tư thế bắt đầu nhưng chưa chuyển động |
| `NEED FULL BODY` (cam) | Không thấy đủ chân để phân tích các động tác đứng |
| `NO PERSON` (đỏ) | Không có người trong khung hình |
| `View` | Hướng người: `FRONT` (chính diện), `OBLIQUE` (chéo), `SIDE` (ngang), kèm góc ước lượng |
| `Push-ups`, `Squats`, ... | Số rep đã đếm được của từng động tác; động tác đang tập có màu xanh lá |
| `Knee`, `Elbow`, `Torso` | Góc đầu gối, góc khuỷu tay, độ nghiêng thân (độ) |
| `Progress` | Độ sâu của rep: 0% ở tư thế bắt đầu, 100% ở cuối tầm |
| `Not deep enough` | Rep vừa rồi chưa đủ sâu nên không được tính |
| `Tracking lost` | Vừa mất dấu, đang giữ lại khung xương cuối cùng |

Màu khung xương:

- **Cam:** các điểm bên trái theo nhãn của MediaPipe.
- **Xanh dương:** các điểm bên phải.
- **Trắng:** đường nối giữa hai bên.
- **Màu tối, nét mảnh:** điểm có độ tin cậy thấp, ví dụ tay chân ở phía xa camera. Các điểm này được làm mờ chứ không bị ẩn.

Chữ trên màn hình là tiếng Anh không dấu vì `cv2.putText` không hiển thị được tiếng Việt có dấu.

---

## 3. Nguyên tắc hoạt động

### 3.1. MediaPipe cho ra dữ liệu gì?

Mô hình Pose Landmarker ước lượng 33 điểm trên cơ thể ở mỗi khung hình, và mỗi điểm có 2 loại tọa độ:

| Loại | Trong code | Đơn vị | Điểm mạnh | Điểm yếu |
|---|---|---|---|---|
| Tọa độ ảnh (2D) | `pose.image` | pixel | Rất chính xác theo mặt phẳng ảnh | Mất thông tin chiều sâu |
| Tọa độ thế giới (3D) | `pose.world` | mét, gốc ở giữa hông | Có chiều sâu `z` | `z` là ước lượng từ một camera nên khá nhiễu |

Mỗi điểm còn có `visibility` và `presence`, cho biết điểm đó đáng tin đến đâu. Chương trình gộp hai giá trị này thành `pose.vis`.

### 3.2. Vì sao góc nhìn lại là vấn đề?

Nếu chỉ tính góc trên ảnh 2D, kết quả sẽ sai khi người quay mặt vào camera. Lúc squat, đùi hướng về phía camera nên trên ảnh trông rất ngắn, và góc đầu gối đo được không còn đúng. Ngược lại, nếu chỉ dùng 3D thì lại chịu nhiễu của trục `z`, trong khi ở góc ngang ảnh 2D đã cho kết quả rất tốt.

Ý tưởng chính của chương trình là **tự biết mình đang được nhìn từ hướng nào, rồi chọn nguồn dữ liệu đáng tin nhất cho hướng đó**:

| Hướng nhìn | Nguồn tin cậy | Vì sao |
|---|---|---|
| Ngang | Góc **2D** | Chuyển động nằm gần như trọn trong mặt phẳng ảnh |
| Chính diện | Góc **3D** kết hợp **độ tụt theo trục dọc** | Chuyển động hướng về camera, nên ảnh 2D bị co ngắn |
| Chéo | Trộn dần giữa hai cách trên | Tránh kết quả bị nhảy đột ngột khi người xoay |

### 3.3. Phân biệt các động tác

Chương trình không dùng mạng phân loại đã huấn luyện mà dùng **luật hình học**, chia làm 2 bước:

1. **Tư thế:** thân nằm ngang và tay chống sàn là `PLANK`. Hông sát sàn và gối co cao hơn hông là `FLOOR`. Còn lại, nếu thấy chân thì là `UPRIGHT`.
2. **Chuyển động:** mỗi tư thế chỉ theo dõi những động tác thuộc về nó. Máy trạng thái sẽ đếm rep khi người đi trọn đỉnh → đáy → đỉnh.

| Tư thế | Động tác | Dấu hiệu theo dõi |
|---|---|---|
| `PLANK` | Push-up | Khuỷu tay gập, vai hạ gần bàn tay |
| `UPRIGHT` | Squat | Gối gập **và** hông hạ xuống |
| `UPRIGHT` | Nhảy dang tay chân | Hai tay lên cao **và** hai chân dang rộng |
| `UPRIGHT` | Nâng cao đùi | Một đùi nâng cao hơn đùi kia **và** bàn chân bên đó rời sàn |
| `FLOOR` | Gập bụng | Thân đi từ nằm ngang đến gần thẳng đứng |

Trong `UPRIGHT`, ba động tác được theo dõi cùng lúc. Chúng không lẫn vào nhau vì mỗi động tác đòi hỏi một dấu hiệu mà hai động tác kia không có.

### 3.4. Giữ khung xương ở mọi hướng

Có 3 cơ chế giúp khung xương không bị mất:

- **Không lọc theo độ tin cậy khi vẽ:** cả 33 điểm luôn được vẽ. Điểm tin cậy thấp chỉ bị làm tối đi (thường gặp ở tay chân phía xa khi đứng ngang).
- **Giữ tư thế cuối khi mất dấu:** nếu MediaPipe không thấy người, ví dụ lúc đang xoay, khung xương cuối được giữ thêm tối đa 1,5 giây (`HOLD_SECONDS`).
- **Làm mượt:** bộ lọc One Euro giảm rung, và ngưỡng tin cậy của mô hình được hạ xuống `0.3` để bám theo người tốt hơn.

---

## 4. Luồng hoạt động

```text
   Webcam / video
         |
         v
  Đọc khung hình, lật gương (chỉ với webcam)
         |
         v
  Đổi BGR -> RGB, đưa vào MediaPipe Pose Landmarker
         |
         v
  Có người trong khung hình?
     |                   |
    Không               Có
     |                   |
     v                   v
  Mất dấu <= 1,5 s:    Lọc nhiễu One Euro cho 33 điểm (2D + 3D)
   giữ khung xương cũ    |
  Mất dấu > 1,5 s:       v
   xóa trạng thái      Tính chỉ số: yaw, góc gối/khuỷu/hông,
     |                  độ nghiêng thân, plank_score, floor_score,
     |                  mức dang tay chân, mức nâng đùi
     |                   |
     |                   v
     |                 Xác định tư thế: FLOOR / PLANK / UPRIGHT / UNKNOWN
     |                   |
     |                   v
     |                 Tính progress (0..1) của từng động tác trong tư thế đó
     |                  rồi đưa vào máy trạng thái đếm rep
     |                   |
     +---------+---------+
               |
               v
  Vẽ bảng thông tin, rồi vẽ đủ 33 điểm + 35 đường nối lên trên
               |
               v
  Hiển thị, đọc phím (Q/ESC thoát, R đặt lại), quay lại khung hình tiếp theo
```

---

## 5. Thuật toán chi tiết

### 5.1. Lọc nhiễu One Euro

Bộ lọc trung bình thông thường phải đánh đổi: lọc mạnh thì tọa độ bị trễ, lọc yếu thì khung xương rung. One Euro tự điều chỉnh theo tốc độ: đứng yên thì lọc mạnh, chuyển động nhanh thì lọc nhẹ.

```text
speed   = (raw - value) / dt                     # tốc độ tức thời
speed_f = speed_f + alpha(d_cutoff) * (speed - speed_f)   # làm mượt tốc độ
cutoff  = min_cutoff + beta * |speed_f|          # nhanh -> cutoff cao -> ít trễ
value   = value + alpha(cutoff) * (raw - value)  # giá trị đã lọc

alpha(fc) = 1 / (1 + tau / dt),  với tau = 1 / (2 * pi * fc)
```

Tọa độ ảnh được đổi sang đơn vị "chiều cao khung hình" trước khi lọc. Nhờ vậy, tọa độ 2D và 3D có độ lớn tốc độ gần nhau và dùng chung được một bộ tham số.

### 5.2. Ước lượng hướng nhìn (yaw)

Lấy vector ngang cơ thể bằng cách cộng vector vai trái → vai phải với vector hông trái → hông phải, trong không gian 3D:

```text
across = (vai_phải - vai_trái) + (hông_phải - hông_trái)
yaw    = atan2(|across.z|, |across.x|)
```

- Quay mặt vào camera: vai trải theo trục `x`, nên `yaw` gần 0°.
- Đứng ngang: vai trải theo trục `z`, nên `yaw` gần 90°.

Vì dùng trị tuyệt đối, chương trình không phân biệt quay mặt với quay lưng, hay ngang trái với ngang phải. Điều này không ảnh hưởng đến việc đếm.

Từ `yaw` suy ra trọng số của dữ liệu 2D:

```text
side_weight = ramp(yaw, 30°, 60°)     # 0 khi chính diện, 1 khi đứng ngang
```

### 5.3. Góc khớp không phụ thuộc hướng nhìn

Góc tại khớp `b` của 3 điểm `a`, `b`, `c` tính bằng tích vô hướng:

```text
cos(góc) = (a-b) · (c-b) / (|a-b| * |c-b|)
```

Góc được trộn theo hướng nhìn:

```text
góc_một_bên = side_weight * góc_2D + (1 - side_weight) * góc_3D
```

Sau đó lấy trung bình hai bên trái/phải, có trọng số là bình phương độ tin cậy. Khi đứng ngang, chân tay phía xa bị che nên có `vis` thấp và gần như không ảnh hưởng đến kết quả.

### 5.4. Điểm tư thế plank (`plank_score`)

Có 3 dấu hiệu độc lập, mỗi dấu hiệu cho điểm từ 0 đến 1:

| Dấu hiệu | Công thức | Trọng số | Tác dụng |
|---|---|---|---|
| `torso_flat` | `ramp(torso, 45°, 65°)` | 0,40 | Thân nghiêng gần nằm ngang |
| `hands_on_floor` | `ramp((foot_y - hand_y) / scale, 0.6, 0.25)` | 0,25 | Cổ tay ở gần ngang mức bàn chân, tức tay đang chống sàn |
| `body_flat` | `ramp((ankle_y - shoulder_y) / shoulder_px, 2.2, 1.4) * (1 - side_weight)` | 0,35 | Khi nhìn chính diện, cơ thể nằm dọc theo hướng nhìn nên trông rất thấp so với độ rộng vai |

Điểm cuối cùng:

```text
plank_score = (0.40 * torso_flat + 0.25 * hands_on_floor + 0.35 * body_flat) * (0.4 + 0.6 * body_line)
body_line   = ramp(góc_hông, 100°, 130°)
```

`body_line` là hệ số phạt: nếu hông gập mạnh, ví dụ cúi xuống chạm mũi chân, thì điểm bị giảm mạnh và không bị nhầm là plank. Thân cũng phải nghiêng quá 45° thì `torso_flat` mới có điểm, nên việc đổ người tới trước khi squat không làm tăng nhiều `plank_score`.

Chú ý: `body_flat` là dấu hiệu chính cho push-up nhìn chính diện, vì lúc đó độ nghiêng 3D có thể sai do nhiễu trục `z`. Khi đứng ngang, `body_flat` về 0, nhưng `torso_flat` và `hands_on_floor` đều rõ nên vẫn đủ điểm: 0,40 + 0,25 = 0,65, cao hơn ngưỡng vào 0,5.

### 5.5. Quyết định tư thế có trễ (hysteresis)

Điểm được làm mượt theo thời gian với hằng số `POSTURE_TAU_SECONDS = 0.25`:

```text
plank_avg += (1 - e^(-dt / tau)) * (plank_score - plank_avg)
```

Có 2 ngưỡng khác nhau để tư thế không bị nhảy qua lại khi điểm dao động quanh một mốc:

- `plank_avg >= 0.50`: chuyển sang `PLANK`.
- `plank_avg <= 0.30`: rời `PLANK`, sang `UPRIGHT` nếu thấy chân, sang `UNKNOWN` nếu không.
- Đang `UPRIGHT` và đang dở một rep squat mà cổ chân ra khỏi khung: vẫn giữ `UPRIGHT` nếu còn thấy đầu gối, để rep đó không bị mất. Xong rep mà vẫn chưa thấy cổ chân thì mới chuyển sang `UNKNOWN`.
- Nằm giữa hai ngưỡng: đang `PLANK` thì giữ nguyên. Còn nếu đang không phải `PLANK` thì cập nhật lại `UPRIGHT`/`UNKNOWN` theo việc có thấy chân hay không.

Tư thế `FLOOR` được xét trước `PLANK`, vì khi nằm ngửa thân cũng nằm ngang và tay cũng gần sàn. Điểm `floor_score` là tích của hai dấu hiệu, được làm mượt và dùng hai ngưỡng 0.50 / 0.30 giống `plank_score`:

- Đầu gối cao hơn hông: `ramp(độ cao gối, 0, 0.15 m)`.
- Hông gần ngang mức bàn chân: `ramp(độ cao hông so với cổ chân, 0.30 m, 0.15 m)`. Khi squat, kể cả squat sâu, hông vẫn cao hơn mức này.

Khi tư thế đổi, máy trạng thái và mốc đỉnh được đặt lại để không tính nhầm rep ở đoạn chuyển tiếp. Số rep đã đếm vẫn được giữ.

Ngoài ra, khi điểm tức thời mâu thuẫn với tư thế hiện tại (ví dụ đang `UPRIGHT` nhưng `plank_score > 0.30`), chương trình tạm ngừng cập nhật rep. Nhờ vậy, động tác từ đứng cúi xuống rồi duỗi chân ra plank không bị đếm thành một squat.

### 5.6. Độ sâu của rep (`progress`)

Với squat và push-up, `progress` kết hợp 2 tín hiệu:

| Động tác | Theo góc (`by_angle`) | Theo độ tụt (`by_drop`) |
|---|---|---|
| Squat | `ramp(knee, 160°, 110°)`, nhưng không vượt quá `by_drop + 0.5` | Độ cao hông so với chân trụ (cổ chân thấp hơn) đã giảm bao nhiêu so với lúc đứng, tụt 35% được 1,0 |
| Push-up | `ramp(elbow, 155°, 100°)` | Khoảng cách dọc vai – cổ tay đã giảm bao nhiêu so với lúc tay duỗi, tụt 45% được 1,0 |

```text
angle_weight = 0.5 + 0.3 * side_weight         # chính diện 0,5 | đứng ngang 0,8
progress     = angle_weight * by_angle + (1 - angle_weight) * by_drop
```

Độ tụt theo chiều dọc ít phụ thuộc vào trục `z`, nên được tăng vai trò khi nhìn chính diện. Khi đứng ngang, góc 2D đã đáng tin nên có trọng số lớn hơn.

Giới hạn `by_drop + 0.5` của squat dùng để loại động tác **nâng cao đùi tại chỗ**: gối gập sâu nhưng hông gần như không hạ, nên `progress` không lên tới mức đáy 0,75.

Hai khoảng cách dọc được đổi từ pixel sang mét bằng `pixels_per_meter`: so độ lớn của thân người trên ảnh với độ lớn trong tọa độ 3D. Nhờ vậy, người lùi ra xa trông nhỏ đi trên ảnh nhưng không bị hiểu nhầm là hông đã hạ xuống.

Mốc "đỉnh" do `TopTracker` lưu. Mốc này là giá trị lớn nhất gần đây và giảm dần 2% mỗi giây, nên một lần đo quá cao do nhiễu sẽ dần được quên đi.

Ba động tác còn lại dùng công thức riêng:

| Động tác | Công thức | Vì sao |
|---|---|---|
| Nhảy dang tay chân | `(tay + chân) / 2`, với `tay = ramp(cổ tay cao hơn vai, -0.35 m, 0.25 m)` và `chân = ramp(khoảng cách hai cổ chân, 0.30 m, 0.60 m)` | Lấy trung bình nên chỉ giơ tay hoặc chỉ dang chân thì tối đa được 0,5, không chạm mức đáy 0,75 |
| Nâng cao đùi | Giá trị nhỏ hơn giữa `ramp(chênh lệch độ nâng hai đùi, 0.10, 0.50)` và `ramp(bàn chân nhấc hơn chân kia, 0.05 m, 0.25 m)` | Squat nâng cả hai đùi như nhau nên chênh lệch bằng 0. Chùng chân có một đùi nằm ngang nhưng bàn chân vẫn chạm sàn |
| Gập bụng | `ramp(torso, 70°, 25°)` | Nằm là khoảng 90°, ngồi dậy hẳn là gần 0° |

Với nâng cao đùi, mỗi chân có máy trạng thái riêng (`TwoSideCounter`), số rep là tổng hai chân.

### 5.7. Máy trạng thái đếm rep

```text
  WAIT_TOP --(progress <= 0.20)--> TOP
  TOP      --(progress >= 0.35)--> DOWN    (ghi lại thời điểm bắt đầu)
  DOWN     --(progress >= 0.75)--> BOTTOM
  DOWN     --(progress <= 0.20)--> TOP     (chưa đủ sâu: báo "Not deep enough", không đếm)
  BOTTOM   --(progress <= 0.20)--> TOP     (rep kéo dài >= 0,4 giây: count + 1)
```

Thiết kế này có các tác dụng:

- **Các ngưỡng khác nhau (0,20 / 0,35 / 0,75)** giúp nhiễu nhỏ quanh một mốc không tạo thành rep ảo.
- **`WAIT_TOP`** buộc phải bắt đầu từ đỉnh. Ví dụ, nếu đang ngồi rồi đứng lên thì lần đứng lên đầu tiên không bị đếm.
- **`MIN_REP_SECONDS`** loại bỏ các dao động quá nhanh, không phải động tác thật. Nhảy dang tay chân và nâng cao đùi vốn nhanh nên dùng mức riêng `MIN_FAST_REP_SECONDS` = 0,12 giây.

### 5.8. Khi MediaPipe gọi nhầm chân trái thành chân phải

Nhìn ngang hoặc ngược sáng, MediaPipe có lúc đổi tên hai chân ngay giữa một lần nâng đùi. Nếu không xử lý, mỗi lần đổi tên bị đếm thành một rep: trong video `highknee_track_583.mp4`, 3 lần nâng từng bị đếm thành 7 rep nâng đùi và 1 squat. Có ba lớp bảo vệ:

1. **Đổi tên lại cho đúng (`legs_swapped`).** Chân thật không thể di chuyển quá nhanh. Nếu cả hai chân "nhảy" nhanh hơn `SWAP_SPEED` = 4 m/s so với khung trước, và đổi chéo hai chân lại thì khớp vị trí cũ hơn gấp đôi, chương trình đổi lại. Dùng tốc độ chứ không dùng khoảng cách, để FPS thấp không gây nhầm.
2. **Gộp lần nâng bị cắt đôi (`MIN_REST_SECONDS` = 0,15 giây).** Cùng một chân, hạ xuống rồi phải nghỉ một lúc mới nâng tiếp được. Nghỉ ngắn hơn mức này là do vài khung hình hỏng, nên chỉ tính một rep.
3. **Đang nhấc một chân thì không phải squat.** Khi `thighs` của một bên đạt mức đáy, máy trạng thái của squat được đặt lại.

---

## 6. Giải thích từng dòng code

Số dòng khớp với file [exercise_counter.py](exercise_counter.py). Các dòng trống không được liệt kê.

### 6.1. Thư viện và hằng số

| Dòng | Code | Tác dụng |
|---|---|---|
| 1-8 | `"""Nhan dien va dem 5 dong tac` | Mô tả ngắn về chương trình và cách chạy |
| 11 | `import argparse` | Đọc tham số dòng lệnh |
| 12 | `from dataclasses import dataclass` | Khai báo gọn các lớp chỉ chứa dữ liệu (`Pose`, `Metrics`) |
| 13 | `from pathlib import Path` | Xử lý đường dẫn file |
| 14 | `import sys` | Kiểm tra hệ điều hành qua `sys.platform` |
| 15 | `import time` | Đo thời gian thực bằng `perf_counter` |
| 16 | `from urllib.request import urlretrieve` | Tải model khi còn thiếu |
| 18 | `import cv2` | OpenCV: đọc camera, vẽ, hiển thị cửa sổ |
| 19 | `import mediapipe as mp` | Mô hình ước lượng tư thế |
| 20 | `import numpy as np` | Tính toán vector và ma trận |
| 23-26 | `MODEL_URL = (` | Địa chỉ tải model chính thức |
| 27 | `DEFAULT_MODEL = Path(__file__)` | Model mặc định nằm cùng thư mục với file code |
| 28 | `DEFAULT_VIDEO_DIR = Path(__file__)` | Thư mục `test_videos`, nơi hộp thoại chọn video mở ra đầu tiên |
| 30-40 | `CONNECTIONS = [` | 35 cặp chỉ số landmark cần nối thành khung xương |
| 41 | `LEFT_POINTS = {` | Tập điểm bên trái, dùng để chọn màu |
| 42 | `RIGHT_POINTS = {` | Tập điểm bên phải, dùng để chọn màu |
| 44-49 | `L_SHOULDER, R_SHOULDER = 11, 12` | Đặt tên cho chỉ số của vai, khuỷu, cổ tay, hông, gối, cổ chân |
| 51 | `ELBOW_JOINTS = [` | Bộ ba điểm tính góc khuỷu 2 bên: vai – khuỷu – cổ tay |
| 52 | `KNEE_JOINTS = [` | Bộ ba điểm tính góc gối: hông – gối – cổ chân |
| 53 | `HIP_JOINTS = [` | Bộ ba điểm tính góc hông: vai – hông – gối |
| 54 | `LEGS = [` | Các điểm từ gối đến mũi chân, xen kẽ trái – phải |
| 55 | `OTHER_LEGS = [` | Cùng các điểm đó nhưng của chân bên kia, dùng để đổi chéo |
| 57-63 | `EXERCISES = {` | Danh sách động tác: khóa dùng trong code, tên khi đếm, nhãn khi đang tập |
| 64-68 | `POSTURES = {` | Mỗi tư thế có nhãn khi chưa tập và danh sách động tác được đếm trong tư thế đó |
| 71 | `KNEE_TOP, KNEE_BOTTOM = 160.0, 110.0` | Góc gối ứng với đỉnh và đáy của squat |
| 72 | `ELBOW_TOP, ELBOW_BOTTOM = 155.0, 100.0` | Góc khuỷu ứng với đỉnh và đáy của push-up |
| 73 | `SQUAT_FULL_DROP = 0.35` | Hông tụt 35% được tính là đủ sâu |
| 74 | `PUSHUP_FULL_DROP = 0.45` | Khoảng vai – cổ tay giảm 45% được tính là đủ sâu |
| 75 | `JACK_ARMS =` | Nhảy dang tay chân: cổ tay cao hơn vai bao nhiêu mét, từ lúc buông đến lúc giơ qua đầu |
| 76 | `JACK_LEGS =` | Nhảy dang tay chân: khoảng cách ngang giữa hai cổ chân, từ lúc khép đến lúc dang |
| 77 | `THIGH_LIFT =` | Nâng cao đùi: chênh lệch độ nâng giữa hai đùi (0 = thõng xuống, 1 = nằm ngang) |
| 78 | `FOOT_LIFT =` | Nâng cao đùi: bàn chân nhấc cao hơn chân kia bao nhiêu mét |
| 79 | `SITUP_TOP, SITUP_BOTTOM =` | Gập bụng: độ nghiêng thân khi nằm và khi ngồi dậy |
| 80 | `REP_TOP, REP_START, REP_BOTTOM` | 3 ngưỡng `progress` của máy trạng thái |
| 81 | `SWAP_SPEED =` | Cả hai chân nhanh hơn mức này (mét/giây) thì xét xem MediaPipe có đổi nhầm trái/phải không |
| 82 | `MIN_REP_SECONDS = 0.4` | Rep nhanh hơn 0,4 giây bị bỏ qua |
| 83 | `MIN_FAST_REP_SECONDS =` | Thời gian tối thiểu riêng cho nhảy dang tay chân và nâng cao đùi |
| 84 | `MIN_REST_SECONDS =` | Cùng một chân nghỉ ngắn hơn mức này thì hai lần nâng được gộp làm một |
| 85 | `PLANK_ENTER, PLANK_EXIT = 0.50, 0.30` | Ngưỡng vào và ra tư thế plank |
| 86 | `FLOOR_ENTER, FLOOR_EXIT = 0.50, 0.30` | Ngưỡng vào và ra tư thế nằm / ngồi trên sàn |
| 87 | `POSTURE_TAU_SECONDS = 0.25` | Hằng số thời gian khi làm mượt `plank_score` và `floor_score` |
| 88 | `HOLD_SECONDS = 1.5` | Thời gian giữ khung xương khi mất dấu |
| 89 | `ACTIVE_LABEL_SECONDS = 3.0` | Thời gian giữ nhãn động tác sau một rep |

### 6.2. Hàm toán học

| Dòng | Code | Tác dụng |
|---|---|---|
| 92-94 | `def ramp(value, start, end):` | Đổi giá trị sang thang 0..1 tuyến tính, có chặn hai đầu. `start` có thể lớn hơn `end` để tạo thang ngược, ví dụ góc càng nhỏ thì điểm càng cao |
| 97-98 | `def joint_angle(a, b, c):` | Khai báo hàm tính góc tại đỉnh `b` |
| 99 | `u, v = a - b, c - b` | Tạo 2 vector từ khớp đến 2 điểm kề |
| 100 | `cosine = np.dot(u, v)` | Tính cos của góc; `1e-6` tránh chia cho 0 |
| 101 | `np.degrees(np.arccos(` | Chặn cos về `[-1, 1]` để tránh lỗi làm tròn, rồi đổi sang độ |

### 6.3. Lớp `OneEuroFilter`: lọc nhiễu

| Dòng | Code | Tác dụng |
|---|---|---|
| 104-105 | `class OneEuroFilter:` | Khai báo bộ lọc |
| 107-109 | `def __init__(self, min_cutoff=1.5` | Lưu tham số: `min_cutoff` (lọc khi đứng yên), `beta` (mức nới lỏng theo tốc độ), `d_cutoff` (lọc tốc độ) |
| 111-112 | `def reset(self):` | Xóa trạng thái, dùng khi bắt đầu lại |
| 114-117 | `def _alpha(cutoff, dt):` | Đổi tần số cắt thành hệ số trộn `alpha` |
| 119 | `def __call__(self, raw, t):` | Cho phép gọi `filter(raw, t)` như một hàm |
| 120-122 | `if self.value is None:` | Lần đầu chưa có dữ liệu cũ nên trả về luôn giá trị đầu vào |
| 123 | `dt = max(t - self.time, 1e-3)` | Khoảng thời gian giữa 2 lần gọi, tránh chia cho 0 |
| 124 | `speed = (raw - self.value) / dt` | Tốc độ thay đổi tức thời |
| 125 | `self.speed += self._alpha(` | Làm mượt tốc độ |
| 126 | `cutoff = self.min_cutoff +` | Tần số cắt tăng theo tốc độ |
| 127 | `self.value += self._alpha(cutoff, dt)` | Cập nhật giá trị đã lọc |
| 128-129 | `self.time = t` | Lưu thời điểm và trả về kết quả |

### 6.4. Lớp `TopTracker`: nhớ vị trí đỉnh

| Dòng | Code | Tác dụng |
|---|---|---|
| 132-133 | `class TopTracker:` | Khai báo lớp |
| 135 | `DECAY_PER_SECOND = 0.02` | Mốc đỉnh giảm 2% mỗi giây |
| 137-138 | `def __init__(self):` | Khởi tạo |
| 140-141 | `def reset(self):` | Xóa mốc đỉnh |
| 143-144 | `def drop_ratio(self, value, t):` | Khai báo hàm tính tỷ lệ đã tụt so với đỉnh |
| 145 | `value = max(value, 0.01)` | Đảm bảo giá trị dương để phép chia ổn định |
| 146-147 | `if self.top is None:` | Lần đầu thì lấy luôn giá trị hiện tại làm đỉnh |
| 148-149 | `self.top *= 1.0 -` | Những lần sau giảm dần mốc đỉnh theo thời gian |
| 150 | `self.top = max(self.top, value)` | Nếu giá trị mới cao hơn thì cập nhật đỉnh |
| 151 | `self.time = t` | Lưu thời điểm |
| 152 | `return 1.0 - value / self.top` | Trả về tỷ lệ đã tụt: 0 là ở đỉnh |

### 6.5. Lớp `RepCounter`: máy trạng thái đếm rep

| Dòng | Code | Tác dụng |
|---|---|---|
| 155-156 | `class RepCounter:` | Khai báo lớp |
| 158-163 | `def __init__(self, min_seconds=MIN_REP_SECONDS, min_rest=0.0):` | Khởi tạo thời gian tối thiểu của một rep, thời gian nghỉ tối thiểu giữa hai rep, số rep bằng 0, các mốc thời gian, và trạng thái ban đầu |
| 165-166 | `def restart(self):` | Quay về `WAIT_TOP`, giữ nguyên số rep |
| 168-169 | `def update(self, progress, t):` | Nhận `progress` của khung hình hiện tại và lưu lại để hiển thị |
| 170-172 | `if self.state == "WAIT_TOP":` | Chờ người về đỉnh rồi mới bắt đầu theo dõi |
| 173-175 | `elif self.state == "TOP":` | Bắt đầu đi xuống: chuyển `DOWN`, ghi thời điểm |
| 176-178 | `elif self.state == "DOWN":` | Đủ sâu thì chuyển `BOTTOM` |
| 179-180 | `elif progress <= REP_TOP:` | Quay lên khi chưa đủ sâu: về `TOP`, ghi nhận rep thiếu độ sâu |
| 181-182 | `elif self.state == "BOTTOM" and` | Từ đáy quay về đỉnh: trở lại `TOP` |
| 183-184 | `rested = self.start_time - self.end_time` | Trước rep này đã nghỉ đủ lâu chưa; lưu thời điểm kết thúc để so cho rep sau |
| 185-187 | `if rested and t - self.start_time >= self.min_seconds:` | Đã nghỉ đủ và rep đủ dài thì tăng số rep và lưu thời điểm |
| 189-190 | `def in_rep(self):` | Trả về `True` nếu đang dở một rep (`DOWN` hoặc `BOTTOM`) |
| 192-193 | `def is_active(self, t):` | Trả về `True` nếu đang tập hoặc vừa xong một rep gần đây, dùng để chọn nhãn |

#### Lớp `TwoSideCounter`: đếm riêng từng chân

| Dòng | Code | Tác dụng |
|---|---|---|
| 196-197 | `class TwoSideCounter:` | Khai báo lớp, dùng cho nâng cao đùi |
| 199-200 | `def __init__(self, min_seconds, min_rest):` | Tạo hai máy trạng thái, một cho mỗi chân |
| 202-204 | `def restart(self):` | Đưa cả hai bên về `WAIT_TOP` |
| 206-208 | `def update(self, progress, t):` | Nhận cặp giá trị (trái, phải) và cập nhật từng bên |
| 210-211 | `def in_rep(self):` | Đang dở một rep nếu có ít nhất một bên đang dở |
| 213-214 | `def is_active(self, t):` | Đang tập nếu có ít nhất một bên đang tập |
| 216-218 | `def count(self):` | Số rep là tổng của hai bên. `@property` cho phép viết `counter.count` như với `RepCounter` |
| 220-222 | `def last_rep_time(self):` | Thời điểm rep gần nhất của bên mới hơn |
| 224-226 | `def progress(self):` | Mức nâng của chân đang nâng cao hơn |

### 6.6. Cấu trúc dữ liệu

| Dòng | Code | Tác dụng |
|---|---|---|
| 229-230 | `class Pose:` | Dữ liệu khung xương của một khung hình |
| 231 | `image: np.ndarray` | Tọa độ pixel của 33 điểm |
| 232 | `world: np.ndarray` | Tọa độ 3D theo mét của 33 điểm |
| 233 | `vis: np.ndarray` | Độ tin cậy của 33 điểm |
| 236-237 | `class Metrics:` | Các chỉ số tính ra từ khung xương |
| 238 | `yaw: float` | Góc xoay của người so với camera |
| 239 | `side_weight: float` | Trọng số của dữ liệu 2D |
| 240-241 | `knee: float` | Góc gối và góc khuỷu |
| 242 | `torso: float` | Độ nghiêng thân |
| 243 | `plank_score: float` | Điểm giống tư thế plank |
| 244 | `floor_score: float` | Điểm giống tư thế nằm ngửa hoặc ngồi trên sàn, co gối |
| 245 | `jack: float` | Mức dang tay chân |
| 246 | `thighs: tuple` | Mức nâng đùi của chân trái và chân phải |
| 247 | `hip_height: float` | Độ cao hông so với chân trụ, tính bằng mét |
| 248 | `arm_gap: float` | Khoảng dọc giữa cổ tay và vai, tính bằng mét |
| 249 | `knees_visible: bool` | Có thấy ít nhất một đầu gối hay không |
| 250 | `legs_visible: bool` | Có thấy cả gối lẫn cổ chân của ít nhất một bên hay không |
| 253-254 | `def mean_point(points, a, b):` | Trung điểm của 2 landmark |

### 6.7. Hàm tính góc trộn và chỉ số

| Dòng | Code | Tác dụng |
|---|---|---|
| 257-259 | `def fused_angle(pose, side_weight, joints):` | Khai báo hàm, tạo danh sách chứa góc và trọng số |
| 260 | `for a, b, c in joints:` | Duyệt khớp bên trái và bên phải |
| 261 | `angle_2d = joint_angle(` | Tính góc trên ảnh |
| 262 | `angle_3d = joint_angle(` | Tính góc trong không gian 3D |
| 263 | `angles.append(side_weight * angle_2d` | Trộn 2 góc theo hướng nhìn |
| 264 | `weights.append(min(pose.vis[a]` | Trọng số là bình phương độ tin cậy của điểm yếu nhất |
| 265 | `return float(np.average(` | Trung bình có trọng số của 2 bên |
| 268-269 | `def legs_swapped(` | Kiểm tra MediaPipe có đổi nhầm chân trái/phải ở khung hình này không (xem [mục 5.8](#58-khi-mediapipe-gọi-nhầm-chân-trái-thành-chân-phải)) |
| 270-271 | `def distance(points, previous):` | Khoảng cách trung bình từ 8 điểm của hai chân tới vị trí trước đó |
| 272 | `jumped = distance(` | Hai chân có nhảy nhanh hơn `SWAP_SPEED` không. Nhân với `dt` để đổi tốc độ ra quãng đường |
| 273 | `return jumped and distance(` | Chỉ kết luận đổi nhầm khi đổi chéo lại khớp hơn gấp đôi |
| 276 | `def pixels_per_meter(image, world):` | Tính mỗi mét trên cơ thể ứng với bao nhiêu pixel |
| 278 | `body_px, body_m = image[L_SHOULDER:]` | Lấy các điểm từ vai trở xuống, trên ảnh và trong 3D (bỏ mặt vì ít giá trị về kích thước) |
| 279-280 | `spread_px = np.linalg.norm(` | Độ phân tán của các điểm quanh tâm, trên ảnh và trong 3D |
| 281 | `return max(spread_px /` | Chia hai độ phân tán; tối thiểu 1 để phép chia sau đó ổn định |
| 284 | `def compute_metrics(pose, frame_height):` | Tính mọi chỉ số từ một khung xương |
| 285 | `image, world, vis = pose.image` | Tách dữ liệu cho gọn |
| 287 | `across = (world[R_SHOULDER]` | Vector ngang cơ thể |
| 288 | `yaw = float(np.degrees(np.arctan2(` | Góc xoay so với camera |
| 289 | `side_weight = ramp(yaw, 30.0, 60.0)` | Đổi `yaw` thành trọng số của 2D |
| 291-293 | `knee = fused_angle(` | Tính góc gối, khuỷu, hông |
| 295 | `torso_3d = mean_point(world` | Vector thân trong 3D, từ giữa hông đến giữa vai |
| 296 | `torso_2d = mean_point(image` | Vector thân trên ảnh |
| 297 | `tilt_3d = np.degrees(np.arccos(` | Góc giữa thân và trục dọc trong 3D |
| 298 | `tilt_2d = np.degrees(np.arctan2(` | Góc giữa thân và trục dọc trên ảnh |
| 299 | `torso = float(side_weight * tilt_2d` | Trộn độ nghiêng thân theo hướng nhìn |
| 301-304 | `ankle_y = (image[L_ANKLE][1]` | Độ cao trung bình của cổ chân, hông, vai, cổ tay trên ảnh |
| 305 | `foot_y = max(image[L_ANKLE][1]` | Lấy cổ chân thấp nhất trên ảnh làm mức sàn |
| 306 | `shoulder_px = max(np.linalg.norm(` | Độ rộng vai trên ảnh, tối thiểu 1 pixel |
| 307 | `scale = max(shoulder_px` | Thước đo cơ thể, giúp kết quả không phụ thuộc khoảng cách đến camera |
| 309 | `torso_flat = ramp(torso, 45.0, 65.0)` | Dấu hiệu thân nằm ngang |
| 310 | `hands_on_floor = ramp(` | Dấu hiệu tay chống sàn |
| 311 | `body_flat = ramp(` | Dấu hiệu cơ thể nằm dọc hướng nhìn, chỉ có tác dụng khi nhìn chính diện |
| 312 | `body_line = ramp(hip, 100.0, 130.0)` | Dấu hiệu cơ thể thẳng |
| 313 | `plank_score = (0.40 * torso_flat` | Tổng hợp thành điểm plank |
| 315 | `knees = [vis[knee_id] >= 0.35` | Từng đầu gối có đủ tin cậy và nằm trong khung hình hay không |
| 316 | `ankles = [vis[ankle_id] >= 0.35` | Từng cổ chân có đủ tin cậy hay không |
| 317 | `legs_visible = any(` | Có ít nhất một chân thấy được cả gối lẫn cổ chân |
| 318 | `unit = pixels_per_meter(image, world)` | Hệ số đổi pixel sang mét |
| 321 | `level = side_weight * (hip_y` | Độ cao của cả 33 điểm so với hông, tính bằng mét: trộn 2D và 3D theo hướng nhìn |
| 322 | `knees_above_hip = ramp(` | Dấu hiệu cả hai gối cao hơn hông |
| 323 | `hip_near_floor = ramp(` | Dấu hiệu hông gần ngang mức bàn chân |
| 324 | `floor_score = knees_above_hip` | Nhân hai dấu hiệu, nên phải có cả hai |
| 326 | `arms_up = min(` | Cổ tay cao hơn vai bao nhiêu, lấy bên thấp hơn nên phải giơ cả hai tay |
| 327 | `legs_apart = abs(` | Khoảng cách hai cổ chân đo theo chiều ngang của cơ thể, nên đúng ở mọi góc quay |
| 328 | `jack = (ramp(arms_up` | Trung bình của tay và chân |
| 330-333 | `left_thigh, right_thigh = (` | Độ nâng từng đùi: 0 khi thõng xuống, 1 khi nằm ngang |
| 334 | `thigh_gap, foot_gap =` | Chênh lệch độ nâng hai đùi và độ cao hai bàn chân |
| 335-336 | `thighs = (min(` | Mỗi bên phải vừa nâng đùi vừa nhấc chân; lấy giá trị nhỏ hơn |
| 338-339 | `return Metrics(yaw, side_weight` | Trả về toàn bộ chỉ số |

### 6.8. Lớp `ExerciseAnalyzer`: bộ phân tích chính

| Dòng | Code | Tác dụng |
|---|---|---|
| 342-343 | `class ExerciseAnalyzer:` | Khai báo lớp |
| 345-353 | `def __init__(self):` | Tạo bộ lọc, 2 mốc đỉnh, các trạng thái ban đầu và các bộ đếm |
| 355-358 | `def reset_counts(self):` | Tạo mới bộ đếm cho từng động tác, dùng khi nhấn phím R. Nhảy dang tay chân và nâng cao đùi có thời gian tối thiểu riêng |
| 360-361 | `def counts(self):` | Trả về số rep của từng động tác |
| 363-364 | `def summary(self):` | Ghép thành một dòng chữ để in ra terminal |
| 366-370 | `def current(self, t):` | Chọn động tác để hiển thị: chỉ xét các động tác của tư thế hiện tại, ưu tiên động tác vừa có rep gần nhất |
| 372-374 | `def progress(self, t):` | `progress` của động tác đang tập; chưa tập gì thì lấy giá trị lớn nhất của tư thế đó |
| 376 | `def _extract_pose(self, result` | Đổi kết quả của MediaPipe thành đối tượng `Pose` |
| 377-380 | `raw = np.array(` | Gom mỗi điểm thành 5 số: x, y trên ảnh và x, y, z trong 3D. Nhân x với tỷ lệ khung hình để 2 trục có cùng đơn vị |
| 381 | `vis = np.array(` | Độ tin cậy là giá trị nhỏ hơn giữa `visibility` và `presence` |
| 382-384 | `if self.last_raw is not None and` | Nếu bị đổi nhầm chân thì đổi lại, rồi lưu khung này để so với khung sau |
| 385 | `smooth = self.filter(raw, t)` | Lọc nhiễu |
| 386 | `return Pose(smooth[:, :2] * height` | Đổi tọa độ ảnh về pixel, trả về `Pose` |
| 388 | `def _update_posture(self, metrics, dt):` | Cập nhật tư thế |
| 389-390 | `if self.plank_avg is None:` | Lần đầu thì lấy luôn điểm hiện tại |
| 391-394 | `alpha = 1.0 - np.exp(` | Những lần sau thì làm mượt theo thời gian thực, nên không phụ thuộc FPS |
| 396 | `previous = self.posture` | Lưu tư thế cũ để so sánh |
| 397-398 | `if self.floor_avg >= (FLOOR_EXIT` | Xét tư thế trên sàn trước: ngưỡng ra thấp hơn ngưỡng vào |
| 399-400 | `elif self.plank_avg >= PLANK_ENTER:` | Điểm đủ cao thì chuyển `PLANK` |
| 401 | `elif self.plank_avg <= PLANK_EXIT or` | Điểm đủ thấp, hoặc đang không ở `PLANK` |
| 403 | `in_rep = self.counters["squat"]` | Đang dở một rep squat hoặc nâng cao đùi |
| 404 | `finishing_rep = previous == "UPRIGHT" and` | Đang dở một rep mà vẫn còn thấy đầu gối |
| 405 | `self.posture = "UPRIGHT" if` | Chọn `UPRIGHT` nếu thấy chân hoặc đang dở rep, ngược lại là `UNKNOWN` |
| 406-410 | `if self.posture != previous:` | Khi tư thế đổi, đặt lại mọi máy trạng thái và mốc đỉnh |
| 412 | `def _update_reps(self, metrics, t):` | Tính `progress` và đưa vào bộ đếm |
| 413 | `angle_weight = 0.5 + 0.3` | Trọng số của góc khớp, tăng dần khi đứng ngang |
| 414-417 | `if self.posture == "UPRIGHT" and` | Tạm ngừng khi điểm tức thời mâu thuẫn với tư thế, tức là đang chuyển tiếp |
| 418-420 | `if self.posture == "UPRIGHT":` | Squat: dùng góc gối và độ tụt của hông |
| 421 | `by_angle = min(by_angle, by_drop + 0.5)` | Gối gập mà hông không hạ thì không đủ để đạt đáy |
| 422-423 | `progress = {"squat": angle_weight` | Tư thế đứng: cập nhật cùng lúc squat, nhảy dang tay chân và nâng cao đùi |
| 424-427 | `elif self.posture == "PLANK":` | Push-up: dùng góc khuỷu và khoảng vai – cổ tay |
| 428-429 | `elif self.posture == "FLOOR":` | Gập bụng: dùng độ nghiêng thân |
| 430-431 | `else:` | Tư thế `UNKNOWN`: không đếm |
| 432-433 | `for name, value in progress.items():` | Đưa từng giá trị vào bộ đếm của động tác tương ứng |
| 434-435 | `if self.posture == "UPRIGHT" and max(` | Đang nhấc một chân lên thì đặt lại bộ đếm squat |
| 437 | `def update(self, result, width, height, t):` | Hàm chính, được gọi ở mỗi khung hình |
| 438-439 | `if not result.pose_landmarks:` | Không thấy người: đánh dấu mất dấu |
| 440-444 | `if t - self.last_seen > HOLD_SECONDS:` | Mất dấu quá lâu thì xóa khung xương và làm mới bộ lọc. Chưa quá lâu thì giữ nguyên để vẫn vẽ được |
| 445-447 | `dt = t - self.last_seen` | Có người: tính `dt`, xóa cờ mất dấu, lưu thời điểm |
| 448 | `self.pose = self._extract_pose(` | Lấy khung xương đã lọc |
| 449 | `self.metrics = compute_metrics(` | Tính chỉ số |
| 450 | `self._update_posture(self.metrics, dt)` | Cập nhật tư thế |
| 451 | `self._update_reps(self.metrics, t)` | Cập nhật số rep |
| 453-459 | `def label(self, t):` | Chọn nhãn và màu để hiển thị theo tư thế và trạng thái tập |

### 6.9. Hàm vẽ

| Dòng | Code | Tác dụng |
|---|---|---|
| 462-463 | `def draw_skeleton(frame, pose):` | Khai báo hàm vẽ khung xương |
| 464 | `size = max(1, round(ui_scale(frame)))` | Hệ số độ dày nét theo kích thước ảnh (xem `ui_scale`) |
| 465 | `points = [(int(x), int(y))` | Đổi tọa độ sang số nguyên. **Tất cả điểm đều được giữ lại, không có bước lọc nào** |
| 467-468 | `def shade(color, confidence):` | Làm tối màu nếu độ tin cậy dưới 0,5 |
| 470 | `for a, b in CONNECTIONS:` | Duyệt cả 35 đường nối |
| 471-476 | `if a in LEFT_POINTS and` | Chọn màu theo bên: trái cam, phải xanh, giữa trắng |
| 477 | `confidence = min(pose.vis[a]` | Độ tin cậy của đường nối là của điểm yếu hơn |
| 478 | `thickness = 3 * size if` | Đường tin cậy thấp được vẽ mảnh hơn |
| 479 | `cv2.line(frame, points[a]` | Vẽ đường nối |
| 481 | `for index, point in enumerate(points):` | Duyệt cả 33 điểm |
| 482 | `cv2.circle(frame, point, 4 * size, shade(` | Vẽ chấm đỏ của landmark |
| 483 | `cv2.circle(frame, point, 4 * size, (255, 255, 255)` | Vẽ viền trắng để chấm nổi trên mọi nền |
| 486-487 | `def draw_hud(frame, analyzer, fps, t):` | Khai báo hàm vẽ bảng thông tin |
| 488 | `size = ui_scale(frame)` | Tỷ lệ chữ theo kích thước ảnh, chuẩn là 720p |
| 489 | `panel_w, panel_h =` | Kích thước bảng |
| 490-492 | `overlay = frame.copy()` | Vẽ nền đen rồi trộn để tạo độ trong suốt |
| 494-497 | `def text(content, row` | Hàm con để viết một dòng chữ theo tỷ lệ |
| 499 | `label, label_color = analyzer.label(t)` | Lấy nhãn động tác |
| 500 | `metrics = analyzer.metrics` | Lấy các chỉ số hiện tại |
| 501-502 | `if metrics is None:` | Chưa có người thì hiển thị dấu `-` |
| 503-506 | `else:` | Đổi `yaw` thành chữ FRONT/OBLIQUE/SIDE và định dạng các góc |
| 508 | `text(label, 42, 1.05, label_color, 3)` | Dòng nhãn động tác |
| 509 | `text(f"View: {view}", 78)` | Dòng hướng nhìn |
| 510 | `current, progress = analyzer.current(t)` | Động tác đang tập và độ sâu của nó |
| 511-514 | `for row, (name, count) in enumerate(` | Viết tên và số rep của từng động tác, động tác đang tập có màu xanh lá |
| 515 | `text(f"Knee {knee}` | Dòng các góc |
| 516 | `text(f"Progress:` | Dòng phần trăm độ sâu |
| 514-521 | `bar_left, bar_top =` | Vẽ thanh tiến trình |
| 522 | `text(f"FPS: {fps:.1f}", 304)` | Dòng tốc độ xử lý |
| 524 | `shallow = [` | Các lần tập chưa đủ sâu gần đây. Chỉ xét squat, push-up, gập bụng, và bỏ qua khi đang tập động tác khác |
| 525-526 | `if analyzer.tracking_lost and` | Báo đang mất dấu và giữ khung xương |
| 527-528 | `elif shallow and t - max(shallow) < 1.5:` | Báo rep chưa đủ sâu trong 1,5 giây |
| 531-534 | `def ui_scale(frame):` | Tỷ lệ chữ và nét vẽ: lấy giá trị nhỏ hơn giữa `cao / 720` và `rộng / 960`. Ảnh ngang cho kết quả như trước; video quay dọc thì chữ nhỏ lại để bảng không che kín khung hình |
| 537-538 | `def draw_video_bar(frame, frame_index,` | Chế độ video: vẽ thanh ở đáy khung hình |
| 539-543 | `height, width = frame.shape[:2]` | Vẽ nền đen trong suốt cao 40 px (theo tỷ lệ) |
| 545-546 | `def clock(seconds):` | Đổi số giây thành dạng `phút:giây` |
| 548-553 | `if ended:` | Chọn chữ trạng thái: hết video, đang tạm dừng, hoặc đang phát |
| 554-556 | `info = clock(frame_index / video_fps)` | Thời gian đã phát và tổng thời lượng |
| 558-563 | `font, scale, weight =` | Viết thời gian ở bên trái, trạng thái ở bên phải |
| 565-570 | `left, right = 2 * margin` | Vẽ thanh tiến độ ở khoảng trống giữa hai dòng chữ (nếu đủ chỗ) |
| 573-574 | `def pick_video_file():` | Mở hộp thoại chọn file khi chạy `--video` không kèm đường dẫn |
| 575-576 | `import tkinter as tk` | Chỉ nạp `tkinter` khi cần, chạy webcam không phụ thuộc thư viện này |
| 578-587 | `folder = DEFAULT_VIDEO_DIR if` | Mở hộp thoại ở thư mục `test_videos`, lọc các đuôi video phổ biến, luôn hiện trên cùng |
| 588 | `return path or ""` | Bấm Cancel thì trả về chuỗi rỗng |

### 6.10. Khởi tạo và vòng lặp chính

| Dòng | Code | Tác dụng |
|---|---|---|
| 591-596 | `def ensure_model(model_path):` | Có model thì dùng luôn, chưa có thì tải về |
| 599-600 | `def open_source(source):` | Khai báo hàm mở nguồn hình ảnh |
| 601-602 | `if not source.isdigit():` | Không phải số thì coi là đường dẫn file video |
| 603 | `capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)` | Trên Windows, mở camera qua DirectShow |
| 604-605 | `if not capture.isOpened():` | Nếu không được thì thử cách mặc định |
| 606-607 | `capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)` | Yêu cầu độ phân giải 1280x720 |
| 608 | `capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)` | Giảm bộ đệm để hình ít trễ |
| 609 | `return capture, True` | Trả về camera kèm cờ "đây là webcam" |
| 612-621 | `def create_landmarker(model_path):` | Tạo mô hình ở chế độ `VIDEO` (có theo dõi giữa các khung hình), 1 người, ngưỡng tin cậy thấp `0.3` để khó mất dấu |
| 624 | `def main():` | Điểm bắt đầu của chương trình |
| 625-633 | `parser = argparse.ArgumentParser(` | Khai báo và đọc tham số dòng lệnh, gồm `--video` và `--speed` |
| 635-639 | `source = args.source` | Có `--video` thì dùng đường dẫn đó, bỏ trống thì mở hộp thoại; bấm Cancel thì báo lỗi |
| 640-643 | `if not source.isdigit() and` | Báo lỗi ngay nếu file video không tồn tại hoặc `--speed` âm |
| 645-648 | `try:` | Chuẩn bị model, báo lỗi rõ ràng nếu tải thất bại |
| 650-652 | `capture, is_camera = open_source(` | Mở nguồn hình, báo lỗi nếu không mở được |
| 653-655 | `video_fps = capture.get(` | Lấy FPS của video; giá trị lạ (0 hoặc trên 240) thì dùng 30 |
| 656 | `total_frames = 0 if is_camera` | Tổng số khung hình của video, dùng cho thanh tiến độ |
| 657 | `frame_delay = 0.0 if is_camera` | Thời gian cần cho mỗi khung hình khi phát video: `1 / (FPS × speed)`. Webcam hoặc `--speed 0` thì không chờ |
| 659 | `analyzer = ExerciseAnalyzer()` | Tạo bộ phân tích |
| 660-664 | `if is_camera:` | Tạo cửa sổ hiển thị, tiêu đề ghi phím tắt của webcam hoặc của video |
| 665-669 | `start_time = last_time =` | Khởi tạo các biến thời gian, chỉ số khung hình, FPS. `time_offset` giúp timestamp vẫn tăng dần sau khi phát lại video |
| 670-671 | `paused = ended = False` | Trạng thái tạm dừng / hết video, và khung hình đã vẽ gần nhất (`shown`) để giữ trên màn hình |
| 673-674 | `try:` | Dùng `with` để mô hình tự giải phóng; `finally` bên dưới đóng camera dù có lỗi |
| 675-676 | `while True:` | Vòng lặp cho từng khung hình, ghi lại thời điểm bắt đầu vòng |
| 677-678 | `if not (paused or ended):` | Chỉ đọc khung hình mới khi không tạm dừng và chưa hết video |
| 679-682 | `if not ok:` | Mất camera thì thoát. Video không đọc được khung nào cũng thoát |
| 683-684 | `ended = True` | Hết video: **không thoát**, giữ khung hình cuối và in số rep ra terminal |
| 686-687 | `if is_camera and not args.no_mirror:` | Lật ảnh webcam như gương |
| 689 | `now = time.perf_counter()` | Lấy thời gian hiện tại |
| 690 | `t = now - start_time if is_camera` | Webcam dùng thời gian thực, video dùng thời gian theo số khung hình |
| 691-692 | `timestamp_ms = max(` | Timestamp phải **tăng dần** theo yêu cầu của chế độ `VIDEO` |
| 694 | `rgb = cv2.cvtColor(` | OpenCV dùng BGR, MediaPipe cần RGB |
| 695 | `image = mp.Image(` | Đóng gói ảnh theo định dạng của MediaPipe |
| 696 | `result = landmarker.detect_for_video(` | **Chạy mô hình**, lấy 33 landmark |
| 698 | `height, width = frame.shape[:2]` | Lấy kích thước ảnh |
| 699 | `analyzer.update(result, width, height, t)` | Phân tích tư thế và đếm rep |
| 701-702 | `fps = 0.9 * fps +` | Tính FPS đã làm mượt |
| 703 | `draw_hud(frame, analyzer, fps, t)` | Vẽ bảng thông tin **trước** |
| 704-705 | `if analyzer.pose is not None:` | Vẽ khung xương **sau**, nên bảng không che mờ khung xương |
| 706-707 | `frame_index += 1` | Tăng chỉ số khung hình, lưu khung đã vẽ vào `shown` |
| 709-712 | `display = shown` | Video: vẽ thanh tiến độ lên một bản sao, để khung gốc giữ nguyên khi tạm dừng |
| 713 | `cv2.imshow(window, display)` | Hiển thị kết quả |
| 715-718 | `if paused or ended:` | Tính thời gian chờ: đang phát video thì chờ phần còn lại của `frame_delay` để đúng tốc độ thật, tạm dừng thì chờ 30 ms |
| 719 | `key = cv2.waitKey(wait_ms) & 0xFF` | Đọc phím, đồng thời để cửa sổ cập nhật |
| 720-721 | `if key in (ord("q"), 27) or` | Thoát khi nhấn Q, ESC hoặc đóng cửa sổ |
| 722-723 | `if key == ord("r") and is_camera:` | Webcam: nhấn R để đặt lại bộ đếm |
| 724-731 | `elif key == ord("r"):` | Video: nhấn R để mở lại video từ đầu, tạo bộ phân tích mới và cộng thêm `time_offset` |
| 732-734 | `elif key == ord(" ") and not is_camera` | Video: Space để tạm dừng / chạy tiếp |
| 735-737 | `finally:` | Luôn giải phóng camera và đóng cửa sổ |
| 739 | `print(analyzer.summary())` | In kết quả cuối cùng ra terminal |
| 742-743 | `if __name__ == "__main__":` | Chỉ chạy `main()` khi file được chạy trực tiếp |

---

## 7. Tinh chỉnh tham số

Các hằng số nằm ở dòng 71–89 của [exercise_counter.py](exercise_counter.py).

| Nếu gặp tình huống | Nên chỉnh | Cách chỉnh |
|---|---|---|
| Squat đủ sâu mà không được đếm | `KNEE_BOTTOM`, `SQUAT_FULL_DROP` | Tăng `KNEE_BOTTOM` (ví dụ 120), giảm `SQUAT_FULL_DROP` (ví dụ 0.28) |
| Squat quá nông vẫn được đếm | `KNEE_BOTTOM`, `SQUAT_FULL_DROP` | Giảm `KNEE_BOTTOM` (ví dụ 100), tăng `SQUAT_FULL_DROP` (ví dụ 0.42) |
| Push-up đủ sâu mà không được đếm | `ELBOW_BOTTOM`, `PUSHUP_FULL_DROP` | Tăng `ELBOW_BOTTOM` (ví dụ 110), giảm `PUSHUP_FULL_DROP` (ví dụ 0.38) |
| Push-up không được đếm vì tay không duỗi hết khi lên | `ELBOW_TOP` | Giảm xuống, ví dụ 145 |
| Tư thế nhảy qua lại giữa `PLANK` và `STANDING` | `POSTURE_TAU_SECONDS` | Tăng lên, ví dụ 0.5 |
| Không vào được `PLANK` | `PLANK_ENTER` | Giảm xuống, ví dụ 0.4, và nhớ giữ `PLANK_EXIT` thấp hơn |
| Rep nhanh bị bỏ sót | `MIN_REP_SECONDS` | Giảm xuống, ví dụ 0.25 |
| Nhảy dang tay chân không được đếm | `JACK_ARMS`, `JACK_LEGS` | Giảm số thứ hai, ví dụ `JACK_LEGS = (0.30, 0.50)` nếu bạn dang chân hẹp |
| Nâng cao đùi không được đếm | `THIGH_LIFT` | Giảm số thứ hai, ví dụ `(0.10, 0.40)` |
| Nâng cao đùi bị đếm dư | `MIN_REST_SECONDS` | Tăng nhẹ, ví dụ 0.20 |
| Gập bụng không được đếm | `SITUP_BOTTOM` | Tăng lên, ví dụ 35 |

Để tăng độ chính xác khi máy đủ mạnh, có thể dùng model `pose_landmarker_heavy.task` qua tham số `--model`.

---

## 8. Kiểm thử và giới hạn

### Chạy kiểm thử tự động

```bash
python test_exercise_counter.py
```

Không cần cài thêm thư viện. Toàn bộ 23 bài kiểm thử chạy hết khoảng 1,5 phút trên máy phát triển. Chỉ muốn chạy phần giả lập (nhanh hơn, không cần mô hình) thì gõ `python test_exercise_counter.py SimulationTest StateMachineTest`.

### Đo sai số (MAE) và tốc độ

```bash
python evaluate.py
```

Lệnh trên chạy các video liệt kê trong [test_videos/labels.csv](test_videos/labels.csv), so số rep đếm được với số rep thật rồi in ra MAE của từng bài tập và số mili giây mỗi khung hình. Để đo trên **video tự quay**, tạo một thư mục chứa video và một file `labels.csv` như sau, rồi chạy `python evaluate.py --labels thu_muc/labels.csv`:

```text
file,exercise,reps
nguoi1_squat_nghieng.mp4,squat,15
nguoi1_pushup_cheo.mp4,pushup,12
```

Cột `exercise` là một trong các khóa `pushup`, `squat`, `jack`, `highknee`, `situp`. Cột `reps` là số rep đếm bằng mắt; với `highknee`, mỗi lần nâng một chân là 1 rep. Cột `Other` trong kết quả là số rep bị đếm nhầm sang các động tác khác, bình thường phải bằng 0.

Kết quả đo ngày 20/12/2026 trên máy phát triển (Ryzen 9 7945HX, chạy bằng CPU, video 1280 x 720):

| Video | Rep thật | Mô hình Full | Mô hình Lite |
|---|---|---|---|
| `pushup_side_32308.mp4` | 5 push-up | 5 | 5 |
| `pushup_front_24309.mp4` | 5 push-up | 5 | **4** |
| `squat_front_752.mp4` | 2 squat | 2 | 2 |
| `squat_side_21273.mp4` | 1 squat | 1 | 1 |
| `highknee_indoor_48633.mp4` | 21 nâng đùi | **20** | chưa đo |
| `highknee_track_583.mp4` | 3 nâng đùi | 3 | chưa đo |
| `situp_side_4591.mp4` | 2 gập bụng | 2 | chưa đo |
| Thời gian mỗi khung hình | | 18–20 ms (50–56 FPS) | khoảng 13 ms (79 FPS) |

- Thời gian gồm chạy mô hình và đếm, chưa tính giải mã video và vẽ hình. Mô hình Full đo 3 lần trên cả 7 video, kết quả dao động theo máy. Mô hình Lite chỉ đo 1 lần trên 4 video đầu, trước khi thêm các động tác mới. Riêng phần đếm chỉ mất khoảng 0,3 ms.
- Hai video squat đều bắt đầu khi người đang ở dưới hoặc đang hạ xuống, nên lần đứng lên đầu tiên không được tính, đúng như thiết kế.
- `highknee_indoor`: lần nâng đùi cuối bị sót vì lúc đó máy quay không còn thấy bàn chân. Lần nâng đầu tiên cũng không tính, vì video bắt đầu giữa chừng.
- `highknee_track`: video quay chậm, người ngược sáng. Đây là video làm lộ ra lỗi đổi nhầm chân ở [mục 5.8](#58-khi-mediapipe-gọi-nhầm-chân-trái-thành-chân-phải).
- `situp_side`: lần ngồi dậy thứ ba không tính, vì video hết trước khi người đó nằm xuống.
- **7 video với 39 rep là quá ít để kết luận về độ chính xác**, và chính các video này đã được dùng để sửa lỗi và chọn ngưỡng. Cần đo lại trên video tự quay.
- Các ngưỡng đang được chỉnh cho mô hình Full. Dùng mô hình Lite thì push-up chính diện còn bị sót.

### Đã kiểm thử

**Giả lập khung xương 3D (3.296 lượt chạy, tất cả cho kết quả đúng).** Khung xương được mô phỏng bằng toán, xoay theo các góc rồi chiếu qua camera có phối cảnh (gần to, xa nhỏ), sau đó đưa vào phần xử lý của chương trình:

- **21 kịch bản.** Mỗi kịch bản kiểm tra số rep của cả 5 động tác, nên đếm nhầm sang động tác khác cũng bị coi là sai:
  - Có động tác: squat tay đưa trước, squat tay buông, push-up, nhảy dang tay chân, nâng cao đùi, gập bụng tay sau đầu, gập bụng tay duỗi, đứng → push-up → đứng, đứng → gập bụng → đứng.
  - Tập chưa đủ tầm: squat nông, push-up nông, gập bụng nửa chừng, dậm chân thấp, chỉ giơ tay sang bên, chỉ dang chân (phải đếm 0).
  - Không tập: đứng yên, giơ tay, cúi chạm chân, chạy gót chạm mông, giữ plank, nằm yên (phải đếm 0).
- **5 góc xoay:** 0°, 20°, 45°, 70°, 90°.
- **32 tổ hợp điều kiện:** 4 độ nghiêng camera, chiều sâu đúng hoặc bị nén 30%, 2 bộ nhiễu ngẫu nhiên, có hoặc không mất 5% khung hình.

Riêng gập bụng nửa chừng chỉ được kiểm tra ở góc 45° trở lên. Ở góc chính diện có lượt bị đếm nhầm thành đủ rep (xem phần giới hạn).

**Các tình huống riêng, mỗi tình huống chạy ở cả 5 góc xoay:**

| Tình huống | Kết quả mong đợi |
|---|---|
| Đứng gần camera, lùi ra xa rồi squat ngay | Đếm đủ, không mất rep |
| Đứng xa, tiến lại gần rồi squat | Đếm đủ |
| Cổ chân ra khỏi khung khi đang squat hoặc đang nâng đùi, vẫn thấy gối | Rep đó vẫn được tính |
| Nhãn chân trái/phải bị đổi qua lại khi đang nâng đùi | Đếm đủ, không dư |
| Không thấy cổ chân ngay từ đầu | Không đếm |
| Nâng cao đùi tại chỗ (35°, 60°, 90°) | Không đếm thành squat |
| Chùng chân | Không đếm thành nâng cao đùi |
| Nâng cao đùi 4 bước mỗi giây | Đếm đủ |
| Nhảy dang tay chân 0,65 giây mỗi rep | Đếm đủ |
| Chỉ xử lý được 10 khung hình mỗi giây (cả 5 động tác) | Đếm đủ |
| Push-up quỳ gối | Đếm đủ |

**MediaPipe thật với 7 video người thật trong [test_videos](test_videos/labels.csv):** kết quả ở bảng trên, số rep thật được đếm bằng mắt. Cả 7 video đều cho 0 rep ở các động tác còn lại.

**Video `jack_outdoor_48814.mp4` không nằm trong bảng.** Người trong video giơ tay khi chân khép và hạ tay khi chân dang, ngược với jumping jack chuẩn, và cổ chân nằm ngoài khung hình suốt video. Chương trình đếm 0 rep. Video này chỉ giúp kiểm tra phần tay: khi giơ lên, cổ tay cao hơn vai khoảng 0,41 m; khi buông, thấp hơn vai khoảng 0,37 m. Cả hai đều vượt qua ngưỡng `JACK_ARMS`.

**MediaPipe thật với một đoạn video nhảy** (256 khung hình, không kèm trong repo): đếm 0 rep ở cả 5 động tác. Khi xoay ảnh 90°, độ nghiêng thân đo từ tọa độ 3D đổi từ 11° sang 80,5°. Điều này xác nhận trục tọa độ 3D bám theo ảnh, đúng như thuật toán giả định.

**Vòng lặp webcam với camera giả lập:** cả `main()` được chạy với một video phát theo đồng hồ thật và bỏ qua khung hình cũ giống webcam, gồm cả lật gương và vẽ bảng thông tin. Đếm đúng 5 push-up.

Các phím của chế độ video (Space tạm dừng rồi chạy tiếp, giữ màn hình khi hết video, R phát lại từ đầu, Q thoát) đã được kiểm tra bằng cách chạy `main()` với phím bấm giả lập.

### Chưa kiểm thử

- **Nhảy dang tay chân chưa được đếm đúng lần nào trên video người thật**, vì chưa tìm được video jumping jack chuẩn thấy toàn thân. Phần chân (`JACK_LEGS`) mới chỉ dựa trên giả lập.
- **Nâng cao đùi và gập bụng mới thử với rất ít video** (2 và 1 video). Gập bụng mới chỉ được thử ở góc nhìn từ bên hông.
- **Chưa chạy với webcam thật**, và mới thử với các video ngắn ở trên. Với người tập khác, các ngưỡng có thể cần chỉnh theo [mục 7](#7-tinh-chỉnh-tham-số).
- Chưa thử hộp thoại chọn file (`--video` không kèm đường dẫn) bằng thao tác thật; mới thử trường hợp bấm Cancel bằng giả lập.
- Push-up quỳ gối mới thử bằng giả lập, chưa có video người thật.

### Giới hạn đã biết

- **Push-up nhìn chính diện là trường hợp khó nhất:** thân và chân bị che một phần, và MediaPipe có thể ước lượng kém hơn ở tư thế này.
- **Điểm nằm ngoài khung hình sẽ không nhìn thấy được.** Chương trình vẫn tính và vẽ đủ 33 điểm, nhưng phần vượt ra ngoài ảnh bị cắt, nên cần đứng đủ xa để thấy toàn thân.
- **Chỉ theo dõi 1 người.** Nếu có nhiều người, kết quả có thể nhảy sang người khác.
- **Ngồi xuống và đứng lên khỏi ghế** có dạng giống squat nên có thể bị đếm là squat.
- **Camera đặt quá cao** so với người đang push-up có thể làm `torso` và `body_flat` kém chính xác.
- **Push-up phải duỗi tay gần hết khi lên** (góc khuỷu khoảng 135° trở lên trong giả lập). Nếu tay vẫn còn cong, rep không được tính; có thể giảm `ELBOW_TOP`.
- **Squat nửa vời** (góc gối khoảng 120° trở lên) không được tính. Ở khoảng 108° kết quả còn tùy góc quay: trong giả lập, góc chéo 45° bị sót.
- **Nhảy dang tay chân phải đúng kiểu chuẩn:** tay giơ lên cùng lúc với chân dang ra, và phải thấy cổ chân. Kiểu ngược lại (tay giơ khi chân khép) không được đếm.
- **Gập bụng phải co gối và nên quay từ bên hông.** Nhìn từ phía chân với camera đặt cao, gập nửa chừng vẫn có thể được đếm là đủ. Gập ngắn chỉ nhấc vai (crunch) không được tính.
- **Nâng cao đùi chỉ tính chắc chắn khi đùi lên trên khoảng 70°** so với phương thẳng đứng. Từ 55° đến 70° thì tùy góc quay, có lần được tính có lần không.
- **Chùng chân (lunge) bị đếm là squat**, vì hông cũng hạ và gối cũng gập.
- **Nhãn trái/phải bị đổi khi lật gương** vì ảnh được lật trước khi đưa vào mô hình. Việc này chỉ ảnh hưởng đến màu vẽ, không ảnh hưởng đến kết quả vì thuật toán xử lý cả hai bên.
