# Nhận diện và đếm Push-up / Squat bằng MediaPipe

Chương trình [exercise_counter.py](exercise_counter.py) dùng webcam hoặc file video để nhận biết **push-up** và **squat** rồi tự đếm số lần (rep). Chương trình hoạt động cả khi bạn **quay mặt vào camera** lẫn khi **đứng ngang so với camera**. Ở mọi hướng, **đủ 33 landmark và 35 đường nối** vẫn được vẽ lên màn hình.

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

Thư mục [test_videos](test_videos) có sẵn 4 video ngắn (13–17 giây, nguồn [Mixkit](https://mixkit.co/free-stock-video/), giấy phép miễn phí) để thử:

| File | Nội dung | Rep thật |
|---|---|---|
| `pushup_side_32308.mp4` | Push-up, camera đặt ngang | 5 push-up |
| `pushup_front_24309.mp4` | Push-up, camera đặt chính diện | 5 push-up |
| `squat_front_752.mp4` | Squat kèm ném bóng, camera chính diện | 2 squat |
| `squat_side_21273.mp4` | Squat, camera chéo/ngang, có đoạn cận cảnh mất cổ chân | 1 squat |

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

- **Squat:** cần thấy cả đầu gối và cổ chân, cách camera khoảng 2–3 m. Nếu thiếu chân, màn hình báo `NEED FULL BODY` và không đếm squat.
- **Push-up:** đặt camera thấp, ngang tầm vai hoặc thấp hơn một chút. Đừng đặt laptop trên bàn cao rồi nhìn thẳng xuống sàn.

---

## 2. Đọc thông tin trên màn hình

| Thành phần | Ý nghĩa |
|---|---|
| `SQUAT` / `PUSH-UP` (xanh lá) | Đang thực hiện động tác, hoặc vừa hoàn thành một rep trong 3 giây qua |
| `STANDING - READY` / `PLANK - READY` (vàng) | Đúng tư thế bắt đầu nhưng chưa chuyển động |
| `NEED FULL BODY` (cam) | Không thấy đủ chân để phân tích squat |
| `NO PERSON` (đỏ) | Không có người trong khung hình |
| `View` | Hướng người: `FRONT` (chính diện), `OBLIQUE` (chéo), `SIDE` (ngang), kèm góc ước lượng |
| `Push-ups`, `Squats` | Số rep đã đếm được |
| `Knee`, `Elbow`, `Torso` | Góc đầu gối, góc khuỷu tay, độ nghiêng thân (độ) |
| `Progress` | Độ sâu của rep: 0% ở đỉnh, 100% ở đáy |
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

### 3.3. Phân biệt push-up và squat

Chương trình không dùng mạng phân loại đã huấn luyện mà dùng **luật hình học**, chia làm 2 bước:

1. **Tư thế:** thân nằm ngang và tay chống sàn là `PLANK` (ứng với push-up). Thân thẳng đứng là `UPRIGHT` (ứng với squat).
2. **Chuyển động:** trong `PLANK` thì theo dõi khuỷu tay. Trong `UPRIGHT` thì theo dõi đầu gối. Máy trạng thái sẽ đếm rep khi người đi trọn đỉnh → đáy → đỉnh.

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
     |                  độ nghiêng thân, plank_score
     |                   |
     |                   v
     |                 Xác định tư thế: PLANK / UPRIGHT / UNKNOWN
     |                   |
     |                   v
     |                 Tính progress (0..1) rồi đưa vào máy trạng thái đếm rep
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
- Nằm giữa hai ngưỡng: đang `PLANK` thì giữ nguyên. Còn nếu đang không phải `PLANK` thì cập nhật lại `UPRIGHT`/`UNKNOWN` theo việc có thấy chân hay không.

Khi tư thế đổi, máy trạng thái và mốc đỉnh được đặt lại để không tính nhầm rep ở đoạn chuyển tiếp. Số rep đã đếm vẫn được giữ.

Ngoài ra, khi điểm tức thời mâu thuẫn với tư thế hiện tại (ví dụ đang `UPRIGHT` nhưng `plank_score > 0.30`), chương trình tạm ngừng cập nhật rep. Nhờ vậy, động tác từ đứng cúi xuống rồi duỗi chân ra plank không bị đếm thành một squat.

### 5.6. Độ sâu của rep (`progress`)

`progress` kết hợp 2 tín hiệu:

| Động tác | Theo góc (`by_angle`) | Theo độ tụt (`by_drop`) |
|---|---|---|
| Squat | `ramp(knee, 160°, 110°)` | Độ cao hông so với cổ chân đã giảm bao nhiêu so với lúc đứng, tụt 35% được 1,0 |
| Push-up | `ramp(elbow, 155°, 100°)` | Khoảng cách dọc vai – cổ tay đã giảm bao nhiêu so với lúc tay duỗi, tụt 45% được 1,0 |

```text
angle_weight = 0.5 + 0.3 * side_weight         # chính diện 0,5 | đứng ngang 0,8
progress     = angle_weight * by_angle + (1 - angle_weight) * by_drop
```

Độ tụt theo chiều dọc ít phụ thuộc vào trục `z`, nên được tăng vai trò khi nhìn chính diện. Khi đứng ngang, góc 2D đã đáng tin nên có trọng số lớn hơn.

Mốc "đỉnh" do `TopTracker` lưu. Mốc này là giá trị lớn nhất gần đây và giảm dần 2% mỗi giây, nên tự thích nghi khi người đi xa hoặc lại gần camera.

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
- **`MIN_REP_SECONDS`** loại bỏ các dao động quá nhanh, không phải động tác thật.

---

## 6. Giải thích từng dòng code

Số dòng khớp với file [exercise_counter.py](exercise_counter.py). Các dòng trống không được liệt kê.

### 6.1. Thư viện và hằng số

| Dòng | Code | Tác dụng |
|---|---|---|
| 1-7 | `"""Nhan dien va dem push-up` | Chuỗi mô tả file: mục đích, cách chạy, phím tắt |
| 9 | `import argparse` | Đọc tham số dòng lệnh |
| 10 | `from dataclasses import dataclass` | Khai báo gọn các lớp chỉ chứa dữ liệu (`Pose`, `Metrics`) |
| 11 | `from pathlib import Path` | Xử lý đường dẫn file |
| 12 | `import sys` | Kiểm tra hệ điều hành qua `sys.platform` |
| 13 | `import time` | Đo thời gian thực bằng `perf_counter` |
| 14 | `from urllib.request import urlretrieve` | Tải model khi còn thiếu |
| 16 | `import cv2` | OpenCV: đọc camera, vẽ, hiển thị cửa sổ |
| 17 | `import mediapipe as mp` | Mô hình ước lượng tư thế |
| 18 | `import numpy as np` | Tính toán vector và ma trận |
| 21-24 | `MODEL_URL = (` | Địa chỉ tải model chính thức |
| 25 | `DEFAULT_MODEL = Path(__file__)` | Model mặc định nằm cùng thư mục với file code |
| 26 | `DEFAULT_VIDEO_DIR = Path(__file__)` | Thư mục `test_videos`, nơi hộp thoại chọn video mở ra đầu tiên |
| 28-38 | `CONNECTIONS = [` | 35 cặp chỉ số landmark cần nối thành khung xương |
| 39 | `LEFT_POINTS = {` | Tập điểm bên trái, dùng để chọn màu |
| 40 | `RIGHT_POINTS = {` | Tập điểm bên phải, dùng để chọn màu |
| 42-47 | `L_SHOULDER, R_SHOULDER = 11, 12` | Đặt tên cho chỉ số của vai, khuỷu, cổ tay, hông, gối, cổ chân |
| 49 | `ELBOW_JOINTS = [` | Bộ ba điểm tính góc khuỷu 2 bên: vai – khuỷu – cổ tay |
| 50 | `KNEE_JOINTS = [` | Bộ ba điểm tính góc gối: hông – gối – cổ chân |
| 51 | `HIP_JOINTS = [` | Bộ ba điểm tính góc hông: vai – hông – gối |
| 53 | `KNEE_TOP, KNEE_BOTTOM = 160.0, 110.0` | Góc gối ứng với đỉnh và đáy của squat |
| 54 | `ELBOW_TOP, ELBOW_BOTTOM = 155.0, 100.0` | Góc khuỷu ứng với đỉnh và đáy của push-up |
| 55 | `SQUAT_FULL_DROP = 0.35` | Hông tụt 35% được tính là đủ sâu |
| 56 | `PUSHUP_FULL_DROP = 0.45` | Khoảng vai – cổ tay giảm 45% được tính là đủ sâu |
| 57 | `REP_TOP, REP_START, REP_BOTTOM` | 3 ngưỡng `progress` của máy trạng thái |
| 58 | `MIN_REP_SECONDS = 0.4` | Một rep phải kéo dài ít nhất 0,4 giây |
| 59 | `PLANK_ENTER, PLANK_EXIT = 0.50, 0.30` | Ngưỡng vào và ra tư thế plank |
| 60 | `POSTURE_TAU_SECONDS = 0.25` | Hằng số thời gian khi làm mượt `plank_score` |
| 61 | `HOLD_SECONDS = 1.5` | Thời gian giữ khung xương khi mất dấu |
| 62 | `ACTIVE_LABEL_SECONDS = 3.0` | Thời gian giữ nhãn động tác sau một rep |

### 6.2. Hàm toán học

| Dòng | Code | Tác dụng |
|---|---|---|
| 65-67 | `def ramp(value, start, end):` | Đổi giá trị sang thang 0..1 tuyến tính, có chặn hai đầu. `start` có thể lớn hơn `end` để tạo thang ngược, ví dụ góc càng nhỏ thì điểm càng cao |
| 70-71 | `def joint_angle(a, b, c):` | Khai báo hàm tính góc tại đỉnh `b` |
| 72 | `u, v = a - b, c - b` | Tạo 2 vector từ khớp đến 2 điểm kề |
| 73 | `cosine = np.dot(u, v)` | Tính cos của góc; `1e-6` tránh chia cho 0 |
| 74 | `np.degrees(np.arccos(` | Chặn cos về `[-1, 1]` để tránh lỗi làm tròn, rồi đổi sang độ |

### 6.3. Lớp `OneEuroFilter`: lọc nhiễu

| Dòng | Code | Tác dụng |
|---|---|---|
| 77-78 | `class OneEuroFilter:` | Khai báo bộ lọc |
| 80-82 | `def __init__(self, min_cutoff=1.5` | Lưu tham số: `min_cutoff` (lọc khi đứng yên), `beta` (mức nới lỏng theo tốc độ), `d_cutoff` (lọc tốc độ) |
| 84-85 | `def reset(self):` | Xóa trạng thái, dùng khi bắt đầu lại |
| 87-90 | `def _alpha(cutoff, dt):` | Đổi tần số cắt thành hệ số trộn `alpha` |
| 92 | `def __call__(self, raw, t):` | Cho phép gọi `filter(raw, t)` như một hàm |
| 93-95 | `if self.value is None:` | Lần đầu chưa có dữ liệu cũ nên trả về luôn giá trị đầu vào |
| 96 | `dt = max(t - self.time, 1e-3)` | Khoảng thời gian giữa 2 lần gọi, tránh chia cho 0 |
| 97 | `speed = (raw - self.value) / dt` | Tốc độ thay đổi tức thời |
| 98 | `self.speed += self._alpha(` | Làm mượt tốc độ |
| 99 | `cutoff = self.min_cutoff +` | Tần số cắt tăng theo tốc độ |
| 100 | `self.value += self._alpha(cutoff, dt)` | Cập nhật giá trị đã lọc |
| 101-102 | `self.time = t` | Lưu thời điểm và trả về kết quả |

### 6.4. Lớp `TopTracker`: nhớ vị trí đỉnh

| Dòng | Code | Tác dụng |
|---|---|---|
| 105-106 | `class TopTracker:` | Khai báo lớp |
| 108 | `DECAY_PER_SECOND = 0.02` | Mốc đỉnh giảm 2% mỗi giây |
| 110-111 | `def __init__(self):` | Khởi tạo |
| 113-114 | `def reset(self):` | Xóa mốc đỉnh |
| 116-117 | `def drop_ratio(self, value, t):` | Khai báo hàm tính tỷ lệ đã tụt so với đỉnh |
| 118 | `value = max(value, 1.0)` | Đảm bảo giá trị dương để phép chia ổn định |
| 119-120 | `if self.top is None:` | Lần đầu thì lấy luôn giá trị hiện tại làm đỉnh |
| 121-122 | `self.top *= 1.0 -` | Những lần sau giảm dần mốc đỉnh theo thời gian |
| 123 | `self.top = max(self.top, value)` | Nếu giá trị mới cao hơn thì cập nhật đỉnh |
| 124 | `self.time = t` | Lưu thời điểm |
| 125 | `return 1.0 - value / self.top` | Trả về tỷ lệ đã tụt: 0 là ở đỉnh |

### 6.5. Lớp `RepCounter`: máy trạng thái đếm rep

| Dòng | Code | Tác dụng |
|---|---|---|
| 128-129 | `class RepCounter:` | Khai báo lớp |
| 131-135 | `def __init__(self):` | Khởi tạo số rep bằng 0, các mốc thời gian, và trạng thái ban đầu |
| 137-138 | `def restart(self):` | Quay về `WAIT_TOP`, giữ nguyên số rep |
| 140 | `def update(self, progress, t):` | Cập nhật theo `progress` của khung hình hiện tại |
| 141-143 | `if self.state == "WAIT_TOP":` | Chờ người về đỉnh rồi mới bắt đầu theo dõi |
| 144-146 | `elif self.state == "TOP":` | Bắt đầu đi xuống: chuyển `DOWN`, ghi thời điểm |
| 147-149 | `elif self.state == "DOWN":` | Đủ sâu thì chuyển `BOTTOM` |
| 150-151 | `elif progress <= REP_TOP:` | Quay lên khi chưa đủ sâu: về `TOP`, ghi nhận rep thiếu độ sâu |
| 152-153 | `elif self.state == "BOTTOM" and` | Từ đáy quay về đỉnh: trở lại `TOP` |
| 154-156 | `if t - self.start_time >= MIN_REP_SECONDS:` | Đủ thời gian tối thiểu thì tăng số rep và lưu thời điểm |
| 158-159 | `def is_active(self, t):` | Trả về `True` nếu đang tập hoặc vừa xong một rep gần đây, dùng để chọn nhãn |

### 6.6. Cấu trúc dữ liệu

| Dòng | Code | Tác dụng |
|---|---|---|
| 162-163 | `class Pose:` | Dữ liệu khung xương của một khung hình |
| 164 | `image: np.ndarray` | Tọa độ pixel của 33 điểm |
| 165 | `world: np.ndarray` | Tọa độ 3D theo mét của 33 điểm |
| 166 | `vis: np.ndarray` | Độ tin cậy của 33 điểm |
| 169-170 | `class Metrics:` | Các chỉ số tính ra từ khung xương |
| 171 | `yaw: float` | Góc xoay của người so với camera |
| 172 | `side_weight: float` | Trọng số của dữ liệu 2D |
| 173-174 | `knee: float` | Góc gối và góc khuỷu |
| 175 | `torso: float` | Độ nghiêng thân |
| 176 | `plank_score: float` | Điểm giống tư thế plank |
| 177 | `hip_height: float` | Độ cao hông so với cổ chân, tính bằng pixel |
| 178 | `arm_gap: float` | Khoảng dọc giữa cổ tay và vai, tính bằng pixel |
| 179 | `legs_visible: bool` | Có thấy chân hay không |
| 182-183 | `def mean_point(points, a, b):` | Trung điểm của 2 landmark |

### 6.7. Hàm tính góc trộn và chỉ số

| Dòng | Code | Tác dụng |
|---|---|---|
| 186-188 | `def fused_angle(pose, side_weight, joints):` | Khai báo hàm, tạo danh sách chứa góc và trọng số |
| 189 | `for a, b, c in joints:` | Duyệt khớp bên trái và bên phải |
| 190 | `angle_2d = joint_angle(` | Tính góc trên ảnh |
| 191 | `angle_3d = joint_angle(` | Tính góc trong không gian 3D |
| 192 | `angles.append(side_weight * angle_2d` | Trộn 2 góc theo hướng nhìn |
| 193 | `weights.append(min(pose.vis[a]` | Trọng số là bình phương độ tin cậy của điểm yếu nhất |
| 194 | `return float(np.average(` | Trung bình có trọng số của 2 bên |
| 197 | `def compute_metrics(pose, frame_height):` | Tính mọi chỉ số từ một khung xương |
| 198 | `image, world, vis = pose.image` | Tách dữ liệu cho gọn |
| 200 | `across = (world[R_SHOULDER]` | Vector ngang cơ thể |
| 201 | `yaw = float(np.degrees(np.arctan2(` | Góc xoay so với camera |
| 202 | `side_weight = ramp(yaw, 30.0, 60.0)` | Đổi `yaw` thành trọng số của 2D |
| 204-206 | `knee = fused_angle(` | Tính góc gối, khuỷu, hông |
| 208 | `torso_3d = mean_point(world` | Vector thân trong 3D, từ giữa hông đến giữa vai |
| 209 | `torso_2d = mean_point(image` | Vector thân trên ảnh |
| 210 | `tilt_3d = np.degrees(np.arccos(` | Góc giữa thân và trục dọc trong 3D |
| 211 | `tilt_2d = np.degrees(np.arctan2(` | Góc giữa thân và trục dọc trên ảnh |
| 212 | `torso = float(side_weight * tilt_2d` | Trộn độ nghiêng thân theo hướng nhìn |
| 214-217 | `ankle_y = (image[L_ANKLE][1]` | Độ cao trung bình của cổ chân, hông, vai, cổ tay trên ảnh |
| 218 | `foot_y = max(image[L_ANKLE][1]` | Lấy cổ chân thấp nhất trên ảnh làm mức sàn |
| 219 | `shoulder_px = max(np.linalg.norm(` | Độ rộng vai trên ảnh, tối thiểu 1 pixel |
| 220 | `scale = max(shoulder_px` | Thước đo cơ thể, giúp kết quả không phụ thuộc khoảng cách đến camera |
| 222 | `torso_flat = ramp(torso, 45.0, 65.0)` | Dấu hiệu thân nằm ngang |
| 223 | `hands_on_floor = ramp(` | Dấu hiệu tay chống sàn |
| 224 | `body_flat = ramp(` | Dấu hiệu cơ thể nằm dọc hướng nhìn, chỉ có tác dụng khi nhìn chính diện |
| 225 | `body_line = ramp(hip, 100.0, 130.0)` | Dấu hiệu cơ thể thẳng |
| 226 | `plank_score = (0.40 * torso_flat` | Tổng hợp thành điểm plank |
| 228-231 | `legs_visible = any(` | Có ít nhất một chân với gối và cổ chân đủ tin cậy, đồng thời gối nằm trong khung hình |
| 232-233 | `return Metrics(yaw, side_weight` | Trả về toàn bộ chỉ số |

### 6.8. Lớp `ExerciseAnalyzer`: bộ phân tích chính

| Dòng | Code | Tác dụng |
|---|---|---|
| 236-237 | `class ExerciseAnalyzer:` | Khai báo lớp |
| 239-248 | `def __init__(self):` | Tạo bộ lọc, 2 bộ đếm, 2 mốc đỉnh và các trạng thái ban đầu |
| 250-251 | `def reset_counts(self):` | Tạo mới 2 bộ đếm, dùng khi nhấn phím R |
| 253 | `def _extract_pose(self, result` | Đổi kết quả của MediaPipe thành đối tượng `Pose` |
| 254-257 | `raw = np.array(` | Gom mỗi điểm thành 5 số: x, y trên ảnh và x, y, z trong 3D. Nhân x với tỷ lệ khung hình để 2 trục có cùng đơn vị |
| 258 | `smooth = self.filter(raw, t)` | Lọc nhiễu |
| 259 | `vis = np.array(` | Độ tin cậy là giá trị nhỏ hơn giữa `visibility` và `presence` |
| 260 | `return Pose(smooth[:, :2] * height` | Đổi tọa độ ảnh về pixel, trả về `Pose` |
| 262 | `def _update_posture(self, metrics, dt):` | Cập nhật tư thế |
| 263-264 | `if self.plank_avg is None:` | Lần đầu thì lấy luôn điểm hiện tại |
| 265-267 | `alpha = 1.0 - np.exp(` | Những lần sau thì làm mượt theo thời gian thực, nên không phụ thuộc FPS |
| 269 | `previous = self.posture` | Lưu tư thế cũ để so sánh |
| 270-271 | `if self.plank_avg >= PLANK_ENTER:` | Điểm đủ cao thì chuyển `PLANK` |
| 272-273 | `elif self.plank_avg <= PLANK_EXIT or` | Điểm đủ thấp, hoặc đang không ở `PLANK`: chọn `UPRIGHT` nếu thấy chân, ngược lại là `UNKNOWN` |
| 274-278 | `if self.posture != previous:` | Khi tư thế đổi, đặt lại máy trạng thái và mốc đỉnh |
| 280 | `def _update_reps(self, metrics, t):` | Tính `progress` và đưa vào bộ đếm |
| 281 | `angle_weight = 0.5 + 0.3` | Trọng số của góc khớp, tăng dần khi đứng ngang |
| 282-285 | `if self.posture == "UPRIGHT" and` | Tạm ngừng khi điểm tức thời mâu thuẫn với tư thế, tức là đang chuyển tiếp |
| 286-289 | `if self.posture == "UPRIGHT":` | Squat: dùng góc gối và độ tụt của hông |
| 290-293 | `elif self.posture == "PLANK":` | Push-up: dùng góc khuỷu và khoảng vai – cổ tay |
| 294-296 | `else:` | Tư thế `UNKNOWN`: không đếm |
| 297 | `self.progress = angle_weight * by_angle` | Trộn 2 tín hiệu thành `progress` |
| 298 | `counter.update(self.progress, t)` | Cập nhật máy trạng thái |
| 300 | `def update(self, result, width, height, t):` | Hàm chính, được gọi ở mỗi khung hình |
| 301-302 | `if not result.pose_landmarks:` | Không thấy người: đánh dấu mất dấu |
| 303-308 | `if t - self.last_seen > HOLD_SECONDS:` | Mất dấu quá lâu thì xóa khung xương và làm mới bộ lọc. Chưa quá lâu thì giữ nguyên để vẫn vẽ được |
| 309-311 | `dt = t - self.last_seen` | Có người: tính `dt`, xóa cờ mất dấu, lưu thời điểm |
| 312 | `self.pose = self._extract_pose(` | Lấy khung xương đã lọc |
| 313 | `self.metrics = compute_metrics(` | Tính chỉ số |
| 314 | `self._update_posture(self.metrics, dt)` | Cập nhật tư thế |
| 315 | `self._update_reps(self.metrics, t)` | Cập nhật số rep |
| 317-328 | `def label(self, t):` | Chọn nhãn và màu để hiển thị theo tư thế và trạng thái tập |

### 6.9. Hàm vẽ

| Dòng | Code | Tác dụng |
|---|---|---|
| 331-332 | `def draw_skeleton(frame, pose):` | Khai báo hàm vẽ khung xương |
| 333 | `size = max(1, round(ui_scale(frame)))` | Hệ số độ dày nét theo kích thước ảnh (xem `ui_scale`) |
| 334 | `points = [(int(x), int(y))` | Đổi tọa độ sang số nguyên. **Tất cả điểm đều được giữ lại, không có bước lọc nào** |
| 336-337 | `def shade(color, confidence):` | Làm tối màu nếu độ tin cậy dưới 0,5 |
| 339 | `for a, b in CONNECTIONS:` | Duyệt cả 35 đường nối |
| 340-345 | `if a in LEFT_POINTS and` | Chọn màu theo bên: trái cam, phải xanh, giữa trắng |
| 346 | `confidence = min(pose.vis[a]` | Độ tin cậy của đường nối là của điểm yếu hơn |
| 347 | `thickness = 3 * size if` | Đường tin cậy thấp được vẽ mảnh hơn |
| 348 | `cv2.line(frame, points[a]` | Vẽ đường nối |
| 350 | `for index, point in enumerate(points):` | Duyệt cả 33 điểm |
| 351 | `cv2.circle(frame, point, 4 * size, shade(` | Vẽ chấm đỏ của landmark |
| 352 | `cv2.circle(frame, point, 4 * size, (255, 255, 255)` | Vẽ viền trắng để chấm nổi trên mọi nền |
| 355-356 | `def draw_hud(frame, analyzer, fps, t):` | Khai báo hàm vẽ bảng thông tin |
| 357 | `size = ui_scale(frame)` | Tỷ lệ chữ theo kích thước ảnh, chuẩn là 720p |
| 358 | `panel_w, panel_h =` | Kích thước bảng |
| 359-361 | `overlay = frame.copy()` | Vẽ nền đen rồi trộn để tạo độ trong suốt |
| 363-366 | `def text(content, row` | Hàm con để viết một dòng chữ theo tỷ lệ |
| 368 | `label, label_color = analyzer.label(t)` | Lấy nhãn động tác |
| 369 | `metrics = analyzer.metrics` | Lấy các chỉ số hiện tại |
| 370-371 | `if metrics is None:` | Chưa có người thì hiển thị dấu `-` |
| 372-375 | `else:` | Đổi `yaw` thành chữ FRONT/OBLIQUE/SIDE và định dạng các góc |
| 377 | `text(label, 42, 1.05, label_color, 3)` | Dòng nhãn động tác |
| 378 | `text(f"View: {view}", 78)` | Dòng hướng nhìn |
| 379-380 | `text(f"Push-ups:` | Số rep push-up và squat |
| 381 | `text(f"Knee {knee}` | Dòng các góc |
| 382 | `text(f"Progress:` | Dòng phần trăm độ sâu |
| 383-387 | `bar_left, bar_top =` | Vẽ thanh tiến trình |
| 388 | `text(f"FPS: {fps:.1f}", 256)` | Dòng tốc độ xử lý |
| 390 | `recent_partial = max(` | Thời điểm gần nhất có rep chưa đủ sâu |
| 391-392 | `if analyzer.tracking_lost and` | Báo đang mất dấu và giữ khung xương |
| 393-394 | `elif t - recent_partial < 1.5:` | Báo rep chưa đủ sâu trong 1,5 giây |
| 397-400 | `def ui_scale(frame):` | Tỷ lệ chữ và nét vẽ: lấy giá trị nhỏ hơn giữa `cao / 720` và `rộng / 960`. Ảnh ngang cho kết quả như trước; video quay dọc thì chữ nhỏ lại để bảng không che kín khung hình |
| 403-404 | `def draw_video_bar(frame, frame_index,` | Chế độ video: vẽ thanh ở đáy khung hình |
| 405-409 | `height, width = frame.shape[:2]` | Vẽ nền đen trong suốt cao 40 px (theo tỷ lệ) |
| 411-412 | `def clock(seconds):` | Đổi số giây thành dạng `phút:giây` |
| 414-419 | `if ended:` | Chọn chữ trạng thái: hết video, đang tạm dừng, hoặc đang phát |
| 420-422 | `info = clock(frame_index / video_fps)` | Thời gian đã phát và tổng thời lượng |
| 424-429 | `font, scale, weight =` | Viết thời gian ở bên trái, trạng thái ở bên phải |
| 431-436 | `left, right = 2 * margin` | Vẽ thanh tiến độ ở khoảng trống giữa hai dòng chữ (nếu đủ chỗ) |
| 439-440 | `def pick_video_file():` | Mở hộp thoại chọn file khi chạy `--video` không kèm đường dẫn |
| 441-442 | `import tkinter as tk` | Chỉ nạp `tkinter` khi cần, chạy webcam không phụ thuộc thư viện này |
| 444-453 | `folder = DEFAULT_VIDEO_DIR if` | Mở hộp thoại ở thư mục `test_videos`, lọc các đuôi video phổ biến, luôn hiện trên cùng |
| 454 | `return path or ""` | Bấm Cancel thì trả về chuỗi rỗng |

### 6.10. Khởi tạo và vòng lặp chính

| Dòng | Code | Tác dụng |
|---|---|---|
| 457-462 | `def ensure_model(model_path):` | Có model thì dùng luôn, chưa có thì tải về |
| 465-466 | `def open_source(source):` | Khai báo hàm mở nguồn hình ảnh |
| 467-468 | `if not source.isdigit():` | Không phải số thì coi là đường dẫn file video |
| 469 | `capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)` | Trên Windows, mở camera qua DirectShow |
| 470-471 | `if not capture.isOpened():` | Nếu không được thì thử cách mặc định |
| 472-473 | `capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)` | Yêu cầu độ phân giải 1280x720 |
| 474 | `capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)` | Giảm bộ đệm để hình ít trễ |
| 475 | `return capture, True` | Trả về camera kèm cờ "đây là webcam" |
| 478-487 | `def create_landmarker(model_path):` | Tạo mô hình ở chế độ `VIDEO` (có theo dõi giữa các khung hình), 1 người, ngưỡng tin cậy thấp `0.3` để khó mất dấu |
| 490 | `def main():` | Điểm bắt đầu của chương trình |
| 491-499 | `parser = argparse.ArgumentParser(` | Khai báo và đọc tham số dòng lệnh, gồm `--video` và `--speed` |
| 501-505 | `source = args.source` | Có `--video` thì dùng đường dẫn đó, bỏ trống thì mở hộp thoại; bấm Cancel thì báo lỗi |
| 506-509 | `if not source.isdigit() and` | Báo lỗi ngay nếu file video không tồn tại hoặc `--speed` âm |
| 511-514 | `try:` | Chuẩn bị model, báo lỗi rõ ràng nếu tải thất bại |
| 516-518 | `capture, is_camera = open_source(` | Mở nguồn hình, báo lỗi nếu không mở được |
| 519-521 | `video_fps = capture.get(` | Lấy FPS của video; giá trị lạ (0 hoặc trên 240) thì dùng 30 |
| 522 | `total_frames = 0 if is_camera` | Tổng số khung hình của video, dùng cho thanh tiến độ |
| 523 | `frame_delay = 0.0 if is_camera` | Thời gian cần cho mỗi khung hình khi phát video: `1 / (FPS × speed)`. Webcam hoặc `--speed 0` thì không chờ |
| 525 | `analyzer = ExerciseAnalyzer()` | Tạo bộ phân tích |
| 526-530 | `if is_camera:` | Tạo cửa sổ hiển thị, tiêu đề ghi phím tắt của webcam hoặc của video |
| 531-535 | `start_time = last_time =` | Khởi tạo các biến thời gian, chỉ số khung hình, FPS. `time_offset` giúp timestamp vẫn tăng dần sau khi phát lại video |
| 536-537 | `paused = ended = False` | Trạng thái tạm dừng / hết video, và khung hình đã vẽ gần nhất (`shown`) để giữ trên màn hình |
| 539-540 | `try:` | Dùng `with` để mô hình tự giải phóng; `finally` bên dưới đóng camera dù có lỗi |
| 541-542 | `while True:` | Vòng lặp cho từng khung hình, ghi lại thời điểm bắt đầu vòng |
| 543-544 | `if not (paused or ended):` | Chỉ đọc khung hình mới khi không tạm dừng và chưa hết video |
| 545-548 | `if not ok:` | Mất camera thì thoát. Video không đọc được khung nào cũng thoát |
| 549-551 | `ended = True` | Hết video: **không thoát**, giữ khung hình cuối và in số rep ra terminal |
| 553-554 | `if is_camera and not args.no_mirror:` | Lật ảnh webcam như gương |
| 556 | `now = time.perf_counter()` | Lấy thời gian hiện tại |
| 557 | `t = now - start_time if is_camera` | Webcam dùng thời gian thực, video dùng thời gian theo số khung hình |
| 558-559 | `timestamp_ms = max(` | Timestamp phải **tăng dần** theo yêu cầu của chế độ `VIDEO` |
| 561 | `rgb = cv2.cvtColor(` | OpenCV dùng BGR, MediaPipe cần RGB |
| 562 | `image = mp.Image(` | Đóng gói ảnh theo định dạng của MediaPipe |
| 563 | `result = landmarker.detect_for_video(` | **Chạy mô hình**, lấy 33 landmark |
| 565 | `height, width = frame.shape[:2]` | Lấy kích thước ảnh |
| 566 | `analyzer.update(result, width, height, t)` | Phân tích tư thế và đếm rep |
| 568-569 | `fps = 0.9 * fps +` | Tính FPS đã làm mượt |
| 570 | `draw_hud(frame, analyzer, fps, t)` | Vẽ bảng thông tin **trước** |
| 571-572 | `if analyzer.pose is not None:` | Vẽ khung xương **sau**, nên bảng không che mờ khung xương |
| 573-574 | `frame_index += 1` | Tăng chỉ số khung hình, lưu khung đã vẽ vào `shown` |
| 576-579 | `display = shown` | Video: vẽ thanh tiến độ lên một bản sao, để khung gốc giữ nguyên khi tạm dừng |
| 580 | `cv2.imshow(window, display)` | Hiển thị kết quả |
| 582-585 | `if paused or ended:` | Tính thời gian chờ: đang phát video thì chờ phần còn lại của `frame_delay` để đúng tốc độ thật, tạm dừng thì chờ 30 ms |
| 586 | `key = cv2.waitKey(wait_ms) & 0xFF` | Đọc phím, đồng thời để cửa sổ cập nhật |
| 587-588 | `if key in (ord("q"), 27) or` | Thoát khi nhấn Q, ESC hoặc đóng cửa sổ |
| 589-590 | `if key == ord("r") and is_camera:` | Webcam: nhấn R để đặt lại bộ đếm |
| 591-598 | `elif key == ord("r"):` | Video: nhấn R để mở lại video từ đầu, tạo bộ phân tích mới và cộng thêm `time_offset` |
| 599-601 | `elif key == ord(" ") and not is_camera` | Video: Space để tạm dừng / chạy tiếp |
| 602-604 | `finally:` | Luôn giải phóng camera và đóng cửa sổ |
| 606 | `print(f"Push-ups:` | In kết quả cuối cùng ra terminal |
| 609-610 | `if __name__ == "__main__":` | Chỉ chạy `main()` khi file được chạy trực tiếp |

---

## 7. Tinh chỉnh tham số

Các hằng số nằm ở dòng 53–62 của [exercise_counter.py](exercise_counter.py).

| Nếu gặp tình huống | Nên chỉnh | Cách chỉnh |
|---|---|---|
| Squat đủ sâu mà không được đếm | `KNEE_BOTTOM`, `SQUAT_FULL_DROP` | Tăng `KNEE_BOTTOM` (ví dụ 120), giảm `SQUAT_FULL_DROP` (ví dụ 0.28) |
| Squat quá nông vẫn được đếm | `KNEE_BOTTOM`, `SQUAT_FULL_DROP` | Giảm `KNEE_BOTTOM` (ví dụ 100), tăng `SQUAT_FULL_DROP` (ví dụ 0.42) |
| Push-up đủ sâu mà không được đếm | `ELBOW_BOTTOM`, `PUSHUP_FULL_DROP` | Tăng `ELBOW_BOTTOM` (ví dụ 110), giảm `PUSHUP_FULL_DROP` (ví dụ 0.38) |
| Tư thế nhảy qua lại giữa `PLANK` và `STANDING` | `POSTURE_TAU_SECONDS` | Tăng lên, ví dụ 0.5 |
| Không vào được `PLANK` | `PLANK_ENTER` | Giảm xuống, ví dụ 0.4, và nhớ giữ `PLANK_EXIT` thấp hơn |
| Rep nhanh bị bỏ sót | `MIN_REP_SECONDS` | Giảm xuống, ví dụ 0.25 |

Để tăng độ chính xác khi máy đủ mạnh, có thể dùng model `pose_landmarker_heavy.task` qua tham số `--model`.

---

## 8. Kiểm thử và giới hạn

### Đã kiểm thử

**Giả lập khung xương 3D (1.600 lần chạy, tất cả cho kết quả đúng).** Khung xương được mô phỏng bằng toán, xoay theo các góc rồi chiếu xuống ảnh, sau đó đưa vào phần xử lý của chương trình:

- **10 kịch bản:**
  - Có động tác: squat tay đưa trước, squat tay buông, push-up, và chuyển từ đứng sang push-up rồi đứng lại.
  - Tập chưa đủ sâu: squat nông, push-up nông (phải đếm 0).
  - Không tập: đứng yên, giơ tay, cúi chạm chân, giữ plank (phải đếm 0).
- **5 góc xoay:** 0°, 20°, 45°, 70°, 90°.
- **32 tổ hợp điều kiện:** 4 độ nghiêng camera, chiều sâu đúng hoặc bị nén 30%, 2 bộ nhiễu ngẫu nhiên, có hoặc không mất 5% khung hình.

**MediaPipe thật với video [input.mp4](input.mp4)** (một đoạn video nhảy, không có push-up hay squat):

- MediaPipe tìm thấy người ở cả 256/256 khung hình; đủ 33 điểm được vẽ khi người xoay ngang.
- Đếm 0 rep, đúng với video không có động tác tập.
- Thời gian suy luận khoảng 18 ms mỗi khung hình trên máy này khi ảnh được thu về 1280 x 675. Đây chỉ là thời gian chạy mô hình, chưa tính đọc camera và vẽ.
- Khi xoay ảnh 90°, độ nghiêng thân đo từ tọa độ 3D đổi từ 11° sang 80,5°. Điều này xác nhận trục tọa độ 3D bám theo ảnh, đúng như thuật toán giả định.

**Chế độ video với 4 video người thật trong [test_videos](test_videos)** (số rep thật được đếm bằng mắt, xem từng khung hình cách nhau 0,5 giây):

| Video | Rep thật | Chương trình đếm | Ghi chú |
|---|---|---|---|
| `pushup_side_32308.mp4` | 5 push-up | 5 push-up | Cả 420 khung hình ở tư thế `PLANK` |
| `pushup_front_24309.mp4` | 5 push-up | 5 push-up | Push-up chính diện, trường hợp khó nhất, vẫn đúng |
| `squat_front_752.mp4` | 2 squat | 2 squat | Video bắt đầu khi đang ngồi, nên lần đứng lên đầu tiên không được tính, đúng như thiết kế |
| `squat_side_21273.mp4` | 1 squat | 0 squat | Đoạn cuối camera quay cận cảnh, mất cổ chân nên chương trình báo `NEED FULL BODY` và không đếm, đúng như yêu cầu phải thấy toàn thân |

Các phím của chế độ video (Space tạm dừng rồi chạy tiếp, giữ màn hình khi hết video, R phát lại từ đầu, Q thoát) được kiểm tra bằng cách chạy `main()` với phím bấm giả lập. Khi phát ở `--speed 1`, video 30 FPS chờ khoảng 14 ms sau mỗi khung để đủ 33 ms, tức là đúng tốc độ thật.

### Chưa kiểm thử

- **Chưa chạy với webcam thật**, và mới thử với 4 video ngắn ở trên. Với video hoặc người tập khác, các ngưỡng có thể cần chỉnh theo [mục 7](#7-tinh-chỉnh-tham-số).
- Chưa thử hộp thoại chọn file (`--video` không kèm đường dẫn) bằng thao tác thật; mới thử trường hợp bấm Cancel bằng giả lập.
- Giả lập dùng phép chiếu song song, không có hiệu ứng phối cảnh gần to xa nhỏ như camera thật.

### Giới hạn đã biết

- **Push-up nhìn chính diện là trường hợp khó nhất:** thân và chân bị che một phần, và MediaPipe có thể ước lượng kém hơn ở tư thế này.
- **Điểm nằm ngoài khung hình sẽ không nhìn thấy được.** Chương trình vẫn tính và vẽ đủ 33 điểm, nhưng phần vượt ra ngoài ảnh bị cắt, nên cần đứng đủ xa để thấy toàn thân.
- **Chỉ theo dõi 1 người.** Nếu có nhiều người, kết quả có thể nhảy sang người khác.
- **Ngồi xuống và đứng lên khỏi ghế** có dạng giống squat nên có thể bị đếm là squat.
- **Camera đặt quá cao** so với người đang push-up có thể làm `torso` và `body_flat` kém chính xác.
- **Push-up quỳ gối** chưa được kiểm thử.
- **Nhãn trái/phải bị đổi khi lật gương** vì ảnh được lật trước khi đưa vào mô hình. Việc này chỉ ảnh hưởng đến màu vẽ, không ảnh hưởng đến kết quả vì thuật toán xử lý cả hai bên.
