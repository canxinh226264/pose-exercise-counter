# Hướng dẫn đọc code cho người mới bắt đầu

Tài liệu này dành cho người **chưa biết gì về Python và Computer Vision**. Đọc theo thứ tự từ trên xuống:

- **Phần A:** kiến thức nền tối thiểu (Python + xử lý ảnh) để đọc được code.
- **Phần B:** giải thích từng dòng file [pose_video.py](pose_video.py), file đơn giản, nên đọc trước.
- **Phần C:** giải thích từng dòng file [exercise_counter.py](exercise_counter.py), chương trình đếm 5 động tác: push-up, squat, nhảy dang tay chân, nâng cao đùi, gập bụng.
- **Phần D:** bảng tra cứu toàn bộ thông số và tác dụng khi tăng hoặc giảm.
- **Phần E:** bài tập nhỏ để tự thực hành.

> Mẹo: mở file code ở một bên, tài liệu này ở bên kia. Mỗi mục có ghi số dòng, ví dụ `dòng 63–65`.

---

## Phần A. Kiến thức nền tối thiểu

### A1. Chương trình này làm gì, nói một câu?

> Lấy từng tấm ảnh từ webcam (hoặc video) → đưa cho một **mô hình AI** tên là MediaPipe → mô hình trả về vị trí **33 điểm trên cơ thể** (mũi, vai, khuỷu tay, đầu gối, …) → chương trình **tính góc** ở các khớp và đo khoảng cách → dựa vào đó để biết bạn đang tập **động tác nào** và **đếm số lần**.

Không có "phép màu" nào ở phần đếm: AI chỉ làm bước tìm 33 điểm. Phần còn lại là **hình học lớp 10** (tính góc, khoảng cách) cộng với vài luật "nếu… thì…".

### A2. Ảnh và video trong máy tính

**Ảnh là một bảng số (ma trận).** Một ảnh 1280×720 là một bảng có 720 hàng, 1280 cột. Mỗi ô là một **pixel** (điểm ảnh), chứa 3 số từ 0 đến 255 cho 3 màu.

**Hệ tọa độ ảnh** khác với hệ tọa độ trong toán học:

```text
(0,0) ────────────► x tăng sang phải
  │
  │      • (x=300, y=100)
  │
  ▼
  y tăng XUỐNG DƯỚI
```

Gốc `(0, 0)` nằm ở **góc trên bên trái**, và `y` **tăng khi đi xuống**. Vì vậy trong code, "điểm A thấp hơn điểm B" nghĩa là `A.y > B.y`. Điều này rất quan trọng khi đọc phần tính độ cao hông, tay.

**Màu BGR và RGB.** Mỗi pixel có 3 kênh màu: Đỏ (Red), Xanh lá (Green), Xanh dương (Blue). OpenCV lưu theo thứ tự **B, G, R** (ngược), còn MediaPipe cần **R, G, B**. Nên code phải đổi trước khi đưa ảnh vào MediaPipe. Cũng vì thế, khi bạn thấy màu trong code, hãy đọc theo thứ tự `(B, G, R)`:

| Code | Màu thật |
|---|---|
| `(0, 0, 255)` | Đỏ |
| `(0, 255, 0)` | Xanh lá |
| `(255, 0, 0)` | Xanh dương |
| `(255, 255, 255)` | Trắng |
| `(0, 0, 0)` | Đen |
| `(0, 255, 255)` | Vàng |
| `(255, 255, 0)` | Xanh lơ (cyan) |
| `(0, 165, 255)` | Cam |

**Video là chuỗi ảnh.** Mỗi ảnh gọi là một **khung hình (frame)**. **FPS** (frames per second) là số khung hình mỗi giây. Video 30 FPS nghĩa là mỗi giây có 30 ảnh, mỗi ảnh cách nhau khoảng 33 mili giây.

### A3. MediaPipe Pose và 33 landmark

**MediaPipe** là thư viện của Google. Phần **Pose Landmarker** là một mô hình AI đã được huấn luyện sẵn, nằm trong file `pose_landmarker_full.task`. Bạn không cần tự huấn luyện, chỉ cần gọi nó.

Với mỗi khung hình, mô hình trả về **33 điểm mốc (landmark)**, đánh số từ 0 đến 32:

| Số | Điểm | Số | Điểm |
|---|---|---|---|
| 0 | Mũi | 17 / 18 | Ngón út trái / phải |
| 1, 2, 3 | Mắt trái (trong, giữa, ngoài) | 19 / 20 | Ngón trỏ trái / phải |
| 4, 5, 6 | Mắt phải (trong, giữa, ngoài) | 21 / 22 | Ngón cái trái / phải |
| 7 / 8 | Tai trái / phải | **23 / 24** | **Hông trái / phải** |
| 9 / 10 | Mép miệng trái / phải | **25 / 26** | **Đầu gối trái / phải** |
| **11 / 12** | **Vai trái / phải** | **27 / 28** | **Cổ chân trái / phải** |
| **13 / 14** | **Khuỷu tay trái / phải** | 29 / 30 | Gót chân trái / phải |
| **15 / 16** | **Cổ tay trái / phải** | 31 / 32 | Mũi bàn chân trái / phải |

Những điểm in đậm là các điểm chương trình dùng để tính toán. Quy luật dễ nhớ: từ số 11 trở đi, **số lẻ là bên trái, số chẵn là bên phải** (trái/phải của *người trong ảnh*, không phải của người xem).

Mỗi điểm có các thông tin:

| Thuộc tính | Ý nghĩa |
|---|---|
| `x`, `y` | Vị trí trên ảnh, **đã chuẩn hóa về 0..1**. `x = 0.5` nghĩa là ở giữa chiều ngang. Muốn ra pixel thì nhân với chiều rộng/cao ảnh. |
| `z` | Độ sâu tương đối (gần/xa camera) |
| `visibility` | Xác suất (0..1) điểm này **nhìn thấy được**, không bị che |
| `presence` | Xác suất (0..1) điểm này **có mặt trong khung hình** |

Ngoài ra còn có **tọa độ thế giới (world landmarks)**: 33 điểm đó nhưng tính bằng **mét**, trong không gian 3 chiều, gốc tọa độ đặt ở giữa hai hông. Tọa độ này cho phép tính góc thật trong không gian, kể cả khi người quay mặt vào camera.

### A4. Ba thư viện chính

| Thư viện | Tên trong code | Dùng để |
|---|---|---|
| OpenCV | `cv2` | Mở webcam/video, đọc khung hình, vẽ đường, chữ, hiển thị cửa sổ |
| MediaPipe | `mp` | Chạy mô hình AI tìm 33 điểm |
| NumPy | `np` | Tính toán với mảng số (vector, ma trận): cộng trừ vector, tính độ dài, tính góc |

### A5. Python cấp tốc: những gì bạn sẽ gặp trong code

Đọc lướt bảng này. Khi gặp cú pháp lạ trong code, quay lại tra.

#### Biến và kiểu dữ liệu

```python
count = 0                 # int: số nguyên
fps = 30.0                # float: số thực (có dấu chấm thập phân)
name = "SQUAT"            # str: chuỗi ký tự, nằm trong dấu nháy
ok = True                 # bool: đúng/sai (True / False)
pose = None               # None: "chưa có gì", giống giá trị rỗng
```

Dấu `=` là **gán** (đặt giá trị vào biến), không phải "bằng" như toán học. So sánh bằng dùng `==`.

#### Các kiểu "hộp chứa nhiều giá trị"

```python
danh_sach = [10, 20, 30]          # list: danh sách, có thứ tự, sửa được
cap = (11, 13)                    # tuple: giống list nhưng không sửa được
tap_hop = {1, 2, 3}               # set: tập hợp, không trùng lặp, kiểm tra "có trong" rất nhanh
tu_dien = {"a": 1, "b": 2}        # dict: từ điển, tra cứu giá trị theo khóa
danh_sach[0]                      # lấy phần tử đầu tiên (Python đếm từ 0!) → 10
```

#### Gán nhiều biến cùng lúc

```python
L_SHOULDER, R_SHOULDER = 11, 12   # L_SHOULDER = 11 và R_SHOULDER = 12
a = b = 0                         # cả a và b đều bằng 0
```

#### Hàm (function)

```python
def ramp(value, start, end):      # def = định nghĩa hàm tên ramp, nhận 3 đầu vào
    """Dòng mô tả hàm (docstring)."""
    return ...                    # return = trả kết quả ra ngoài
```

Hàm giống một "cái máy": cho đầu vào, nhận đầu ra. Gọi hàm: `ramp(135, 160, 110)`.

**Thụt lề (indent) rất quan trọng trong Python.** Các dòng thụt vào 4 dấu cách thuộc về khối phía trên. Python không dùng dấu `{ }` như các ngôn ngữ khác.

#### Rẽ nhánh và vòng lặp

```python
if x > 10:          # nếu
    ...
elif x > 5:         # nếu không thì nếu (else if)
    ...
else:               # còn lại
    ...

for a, b in CONNECTIONS:   # lặp qua từng phần tử, mỗi phần tử là một cặp (a, b)
    ...

while True:                # lặp mãi mãi, cho đến khi gặp break
    ...
    break                  # thoát vòng lặp
```

Toán tử logic: `and` (và), `or` (hoặc), `not` (phủ định), `in` (có nằm trong không).

#### Lớp (class) và đối tượng

Lớp là **bản thiết kế**; đối tượng là **sản phẩm làm ra từ bản thiết kế đó**. Ví dụ `RepCounter` là bản thiết kế "bộ đếm"; chương trình tạo mỗi động tác một bộ đếm riêng.

```python
class RepCounter:
    def __init__(self):     # hàm khởi tạo, tự chạy khi tạo đối tượng mới
        self.count = 0      # self = "chính đối tượng này"; self.count là biến riêng của nó

    def update(self, progress, t):   # phương thức (hàm thuộc về lớp)
        ...

squat = RepCounter()        # tạo một đối tượng
squat.update(0.5, 1.2)      # gọi phương thức
print(squat.count)          # đọc thuộc tính
```

#### Những cú pháp "nâng cao" có trong code

| Cú pháp | Ý nghĩa |
|---|---|
| `import cv2` | Nạp thư viện để dùng |
| `import mediapipe as mp` | Nạp thư viện và đặt tên ngắn là `mp` |
| `from pathlib import Path` | Chỉ lấy một phần `Path` từ thư viện `pathlib` |
| `# chú thích` | Ghi chú, Python bỏ qua |
| `"""..."""` | Chuỗi nhiều dòng, thường dùng làm mô tả (docstring) |
| `f"FPS: {fps:.1f}"` | **f-string**: chèn giá trị biến vào chuỗi. `:.1f` = làm tròn 1 chữ số thập phân, `:.0f` = làm tròn số nguyên, `:3.0f` = rộng ít nhất 3 ký tự |
| `[x * 2 for x in ds]` | **List comprehension**: tạo danh sách mới bằng cách biến đổi từng phần tử |
| `any(... for ...)` | Trả về True nếu **ít nhất một** phần tử thỏa điều kiện |
| `try: ... finally: ...` | Khối `finally` **luôn chạy** dù có lỗi hay không, dùng để dọn dẹp (đóng camera) |
| `try: ... except X as exc:` | Bắt lỗi kiểu `X`, lưu vào biến `exc` để xử lý |
| `with A as b:` | Mở tài nguyên `A`, tự đóng khi ra khỏi khối |
| `@dataclass` | Tự động tạo lớp chỉ để chứa dữ liệu, đỡ phải viết `__init__` |
| `@staticmethod` | Phương thức không cần `self` |
| `def __call__(...)` | Cho phép gọi đối tượng như gọi hàm: `self.filter(raw, t)` |
| `*range(11, 33, 2)` | `range(11, 33, 2)` sinh dãy 11, 13, 15, …, 31 (bước 2, không gồm 33). Dấu `*` "trải" dãy đó vào trong tập hợp |
| `a if điều_kiện else b` | Viết tắt của if/else trên một dòng |
| `x & 0xFF` | Phép AND bit, giữ lại 8 bit cuối (giải thích ở Phần B) |
| `1e-6` | Cách viết khoa học: 1 × 10⁻⁶ = 0.000001 |
| `-1e9` | −1 000 000 000, dùng làm "thời điểm rất xa trong quá khứ" |
| `if __name__ == "__main__":` | Chỉ chạy `main()` khi file được chạy trực tiếp, không chạy khi file bị `import` từ file khác |

#### NumPy cơ bản

```python
import numpy as np
a = np.array([3.0, 4.0])
np.linalg.norm(a)        # độ dài vector = √(3² + 4²) = 5
np.dot(u, v)             # tích vô hướng
np.arccos(x)             # arccos, kết quả là radian
np.degrees(r)            # đổi radian → độ
np.arctan2(y, x)         # góc của điểm (x, y), kết quả radian
np.clip(x, 0, 1)         # kẹp x vào khoảng [0, 1]: nhỏ hơn 0 thành 0, lớn hơn 1 thành 1
np.average(ds, weights=w)  # trung bình có trọng số
arr[:, :2]               # lấy mọi hàng, 2 cột đầu (cột 0 và 1)
arr[:, 2:]               # lấy mọi hàng, từ cột 2 đến hết
```

---

## Phần B. File `pose_video.py`: hiển thị khung xương lên video

File này đơn giản hơn: chỉ mở một file video, chạy MediaPipe, vẽ khung xương. Chưa có đếm. Đọc file này trước giúp bạn hiểu "khung sườn" mà file thứ hai cũng dùng.

Cách chạy:

```bash
python pose_video.py --input input.mp4
```

### B1. Cấu trúc tổng thể

```text
pose_video.py
├── import thư viện                 (dòng 3–9)
├── MODEL_URL                       (dòng 12–15)  địa chỉ tải mô hình
├── CONNECTIONS                     (dòng 18–28)  danh sách 35 đường nối giữa các điểm
├── def draw_pose(...)              (dòng 31–49)  vẽ khung xương lên một khung hình
├── def main()                      (dòng 52–141) chương trình chính
└── if __name__ == "__main__":      (dòng 144–145) điểm bắt đầu chạy
```

### B2. Từng dòng

**Dòng 1** — `"""Play a video..."""`: mô tả file, không ảnh hưởng chạy.

**Dòng 3–9** — nạp thư viện:

| Dòng | Lệnh | Để làm gì |
|---|---|---|
| 3 | `import argparse` | Đọc tham số dòng lệnh như `--input input.mp4` |
| 4 | `from pathlib import Path` | Xử lý đường dẫn file |
| 5 | `import time` | Đo thời gian (tính FPS) |
| 6 | `from urllib.request import urlretrieve` | Tải file từ Internet |
| 8 | `import cv2` | OpenCV |
| 9 | `import mediapipe as mp` | MediaPipe |

**Dòng 12–15** — `MODEL_URL`: địa chỉ tải mô hình. Hai chuỗi đặt cạnh nhau trong ngoặc tròn được Python tự nối lại thành một. Tên viết HOA theo quy ước nghĩa là **hằng số** (giá trị không đổi).

**Dòng 18–28** — `CONNECTIONS`: danh sách 35 cặp số. Mỗi cặp `(a, b)` nghĩa là "vẽ một đoạn thẳng nối điểm `a` với điểm `b`". Ví dụ `(11, 13)` nối vai trái với khuỷu trái, `(13, 15)` nối khuỷu trái với cổ tay trái. Nối hết 35 đường là ra hình người que.

**Dòng 31** — `def draw_pose(frame, poses, min_visibility=0.5):`
- `frame`: khung hình (ảnh) cần vẽ lên.
- `poses`: danh sách người tìm được, mỗi người là danh sách 33 điểm.
- `min_visibility=0.5`: **tham số mặc định**. Không truyền vào thì nó bằng 0.5. Điểm có độ tin cậy dưới ngưỡng này sẽ không được vẽ.

**Dòng 32** — `height, width = frame.shape[:2]`: `frame.shape` là `(cao, rộng, 3)`. `[:2]` lấy 2 số đầu.

**Dòng 33** — `for landmarks in poses:` lặp qua từng người.

**Dòng 34** — `coords = {}`: từ điển rỗng, sẽ lưu `số thứ tự điểm → (x, y) pixel`.

**Dòng 35** — `for idx, landmark in enumerate(landmarks):` `enumerate` cho cả số thứ tự `idx` (0..32) lẫn bản thân điểm `landmark`.

**Dòng 36** — `confidence = min(landmark.visibility, landmark.presence)`: lấy giá trị **nhỏ hơn** trong hai chỉ số tin cậy (thận trọng: chỉ tin khi cả hai đều cao).

**Dòng 37–38** — điểm không đủ tin cậy thì `continue` (bỏ qua, sang điểm tiếp theo).

**Dòng 39–40** — điểm nằm ngoài ảnh (x hoặc y ngoài 0..1) thì bỏ qua.

**Dòng 41** — đổi tọa độ chuẩn hóa sang pixel: `x * (width - 1)`. Ví dụ ảnh rộng 1280, `x = 0.5` → pixel 639. `int(...)` làm tròn xuống thành số nguyên vì pixel không có số lẻ.

**Dòng 43–45** — vẽ đường nối: chỉ vẽ khi **cả hai đầu** đều có trong `coords`.
`cv2.line(ảnh, điểm_đầu, điểm_cuối, màu, độ_dày, kiểu_nét)`:
- màu `(255, 255, 0)` = xanh lơ (nhớ thứ tự BGR);
- độ dày `3` pixel;
- `cv2.LINE_AA` = khử răng cưa, nét mịn hơn.

**Dòng 47–48** — vẽ chấm tròn: `cv2.circle(ảnh, tâm, bán_kính, màu, độ_dày)`. Bán kính `4`, màu đỏ, độ dày `-1` nghĩa là **tô kín**.

**Dòng 52–57** — đọc tham số dòng lệnh:

| Tham số | Bắt buộc? | Mặc định | Ý nghĩa |
|---|---|---|---|
| `--input` | Có (`required=True`) | – | Đường dẫn file video |
| `--model` | Không | `pose_landmarker_full.task` | File mô hình |
| `--visibility` | Không | `0.5` | Ngưỡng tin cậy để vẽ một điểm. `type=float` để đổi chữ thành số thực |

`args = parser.parse_args()` đọc những gì bạn gõ, sau đó dùng `args.input`, `args.model`, `args.visibility`.

**Dòng 59–60** — `Path(...).expanduser().resolve()`: đổi thành đường dẫn đầy đủ (`expanduser` hiểu ký hiệu `~` là thư mục người dùng; `resolve` đổi thành đường dẫn tuyệt đối).

**Dòng 61–64** — kiểm tra đầu vào. `parser.error(...)` in lỗi và **dừng chương trình**.

**Dòng 66–72** — nếu chưa có file mô hình thì tải về. `mkdir(parents=True, exist_ok=True)`: tạo thư mục, kể cả thư mục cha, không báo lỗi nếu đã có.

**Dòng 74–76** — `cv2.VideoCapture(đường_dẫn)` mở video. `isOpened()` kiểm tra mở được không.

**Dòng 78–81** — đọc FPS của video. Nếu đọc ra số vô lý (≤ 0 hoặc > 240) thì dùng tạm 30.

**Dòng 82–86** — đọc kích thước video.

**Dòng 88–95** — **cấu hình mô hình MediaPipe**, phần quan trọng:

| Thông số | Giá trị | Ý nghĩa |
|---|---|---|
| `model_asset_path` | đường dẫn `.task` | File mô hình AI |
| `running_mode` | `VIDEO` | Chế độ video: mô hình **nhớ vị trí người ở khung trước** để tìm nhanh hơn ở khung sau. Có 3 chế độ: `IMAGE` (ảnh rời), `VIDEO` (file video), `LIVE_STREAM` (luồng trực tiếp, bất đồng bộ) |
| `num_poses` | `1` | Tìm tối đa 1 người |
| `min_pose_detection_confidence` | `0.5` | Ngưỡng để **bộ phát hiện** kết luận "có người trong ảnh". Thấp hơn → dễ nhận người hơn nhưng dễ nhận nhầm |
| `min_pose_presence_confidence` | `0.5` | Ngưỡng để coi "người vẫn còn trong ảnh" |
| `min_tracking_confidence` | `0.5` | Ngưỡng để **bám theo** người từ khung trước. Dưới ngưỡng này, MediaPipe bỏ bám và chạy lại bộ phát hiện từ đầu (chậm hơn) |

> Cách MediaPipe làm việc: bước 1, **phát hiện** người ở đâu (tốn thời gian). Bước 2, **tìm 33 điểm** trong vùng đó. Ở khung tiếp theo, nó **bám theo** vùng cũ thay vì phát hiện lại, nên nhanh hơn.

**Dòng 97–101** — chuẩn bị:
- `count = 0`: đếm số khung hình đã xử lý.
- `time.perf_counter()`: đồng hồ chính xác cao, trả về số giây.
- `cv2.namedWindow(tên, cv2.WINDOW_NORMAL)`: tạo cửa sổ, `WINDOW_NORMAL` cho phép kéo giãn.

**Dòng 102–103** — `try:` + `with ... as landmarker:` tạo mô hình, tự đóng khi xong.

**Dòng 104** — `while True:` vòng lặp chính, **mỗi vòng xử lý một khung hình**.

**Dòng 106–108** — `ok, frame = video.read()` đọc khung tiếp theo. `ok = False` khi hết video → `break`.

**Dòng 110** — `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`: đổi BGR → RGB cho MediaPipe.

**Dòng 111** — gói ảnh thành định dạng `mp.Image` mà MediaPipe hiểu.

**Dòng 112** — tính **dấu thời gian** (mili giây) của khung hình: khung thứ `count` ở thời điểm `count × 1000 / fps` ms. Chế độ VIDEO **bắt buộc** dấu thời gian tăng dần.

**Dòng 113** — `landmarker.detect_for_video(image, timestamp_ms)`: **chạy AI**. `result.pose_landmarks` là danh sách người, mỗi người 33 điểm.

**Dòng 114** — vẽ khung xương lên `frame` gốc (BGR).

**Dòng 116–119** — tính FPS thực tế:
- `current_fps = 1 / thời_gian_một_vòng`;
- `smoothed_fps = 0.9 * cũ + 0.1 * mới`: **trung bình trượt**. Giữ 90% giá trị cũ, thêm 10% giá trị mới, để con số hiển thị không nhảy loạn.
- `max(now - last_time, 1e-6)`: tránh chia cho 0.

**Dòng 120–121** — `cv2.putText(ảnh, chữ, vị_trí, font, cỡ_chữ, màu, độ_dày, kiểu_nét)`: viết FPS ở tọa độ `(10, 35)`, cỡ `0.85`, màu xanh lá.

**Dòng 123** — `cv2.imshow` hiển thị khung hình lên cửa sổ.

**Dòng 124–125** — tính thời gian chờ để video phát **đúng tốc độ thật**. Ví dụ video 30 FPS cần ~33 ms mỗi khung; nếu xử lý mất 20 ms thì chờ thêm 13 ms. Tối thiểu chờ 1 ms.

**Dòng 126** — `cv2.waitKey(ms)`: chờ phím bấm trong `ms` mili giây, đồng thời cho cửa sổ thời gian vẽ lại. **Không có lệnh này thì cửa sổ không hiện gì.** `& 0xFF` giữ lại 8 bit cuối của mã phím, cho kết quả ổn định giữa các hệ điều hành.

**Dòng 127–128** — `ord("q")` là mã số của phím `q`; `27` là mã phím **ESC** → thoát.

**Dòng 129–136** — `32` là mã phím **Space** → tạm dừng: lặp chờ phím mỗi 50 ms, bấm Space lần nữa để tiếp tục, bấm q/ESC để thoát.

**Dòng 137–139** — `finally`: luôn giải phóng video và đóng mọi cửa sổ.

**Dòng 144–145** — chạy `main()` khi file được chạy trực tiếp.

---

## Phần C. File `exercise_counter.py`: nhận diện và đếm động tác

Cách chạy:

```bash
python exercise_counter.py
```

Phím: **Q** hoặc **ESC** để thoát, **R** để đặt lại bộ đếm.

Muốn xem trên **file video** thay vì webcam (chế độ video):

```bash
python exercise_counter.py --video test_videos/pushup_side_32308.mp4
```

Bỏ trống đường dẫn (chỉ gõ `--video`) thì một hộp thoại hiện ra để chọn file. Trong chế độ video: **Space** tạm dừng / chạy tiếp, **R** phát lại từ đầu, **Q** thoát. Hết video, khung hình cuối và số rep vẫn được giữ trên màn hình.

### C1. Ý tưởng tổng thể (đọc kỹ phần này trước khi đọc code)

Hãy tưởng tượng bạn là huấn luyện viên đang nhìn một người tập. Bạn sẽ làm thế nào để đếm?

1. **Nhìn tư thế:** người đang **đứng**, đang **chống đẩy nằm ngang**, hay đang **nằm ngửa / ngồi trên sàn**? Trong code gọi là `UPRIGHT`, `PLANK` và `FLOOR`. Mỗi tư thế chỉ có vài động tác có thể xảy ra.
2. **Nhìn bộ phận quan trọng:**
   - Squat → nhìn **đầu gối**: đứng thẳng thì góc gối gần 180°, ngồi xuống thì góc gối nhỏ lại.
   - Push-up → nhìn **khuỷu tay**: tay thẳng thì góc gần 180°, hạ người thì góc nhỏ lại.
   - Nhảy dang tay chân → nhìn **hai cổ tay** (có cao hơn vai không) và **hai cổ chân** (có dang rộng không).
   - Nâng cao đùi → so **hai đùi** với nhau: một bên lên cao còn bên kia thõng xuống.
   - Gập bụng → nhìn **thân người**: nằm ngang rồi dựng lên.
3. **Đếm một lần (rep)** khi người đi đủ một vòng: **trên → xuống thấp → lên lại trên**. Nếu xuống chưa đủ sâu mà đã lên thì không đếm.

Có hai khó khăn, và phần lớn code là để giải quyết chúng:

- **Khó khăn 1: dữ liệu bị rung (nhiễu).** AI đoán vị trí điểm mỗi khung hình hơi khác nhau dù bạn đứng yên. → Giải pháp: **bộ lọc làm mượt** `OneEuroFilter`.
- **Khó khăn 2: hướng đứng.** Khi bạn **đứng ngang** camera, góc gối nhìn trên ảnh rất rõ. Khi bạn **quay mặt vào** camera và squat, đùi chĩa thẳng về camera nên trên ảnh trông như không gập. → Giải pháp: chương trình tự đoán bạn đang **quay hướng nào** (`yaw`), rồi **trộn** giữa góc đo trên ảnh 2D và góc đo trong không gian 3D.

### C2. Luồng chạy mỗi khung hình

```text
Đọc khung hình từ webcam (hoặc file video)
   ↓
Lật như gương (để bạn thấy mình như soi gương)
   ↓
Đổi BGR → RGB → đưa vào MediaPipe → nhận 33 điểm
   ↓
ExerciseAnalyzer.update():
   ├─ Làm mượt 33 điểm (OneEuroFilter)
   ├─ Tính chỉ số (compute_metrics): hướng quay, góc gối, góc khuỷu, độ nghiêng thân, điểm plank, điểm nằm sàn,
   │  mức dang tay chân, mức nâng đùi
   ├─ Quyết định tư thế (_update_posture): FLOOR / PLANK / UPRIGHT / UNKNOWN
   └─ Tính độ sâu 0..1 và đếm rep cho từng động tác (_update_reps → RepCounter.update)
   ↓
Vẽ bảng thông tin (draw_hud) và khung xương (draw_skeleton)
   ↓
Hiển thị (video: thêm thanh tiến độ, chờ cho đúng tốc độ thật), đọc phím → quay lại đầu
```

### C3. Bản đồ cấu trúc file

```text
exercise_counter.py
├── Import thư viện                        dòng 11–20
├── Hằng số
│   ├── MODEL_URL, DEFAULT_MODEL,
│   │   DEFAULT_VIDEO_DIR                  dòng 23–28
│   ├── CONNECTIONS, LEFT/RIGHT_POINTS     dòng 30–42   (để vẽ)
│   ├── Số thứ tự các điểm khớp            dòng 44–53
│   ├── EXERCISES, POSTURES                dòng 57–69   danh sách động tác, tư thế
│   └── Ngưỡng và thông số thuật toán      dòng 71–89   ★ quan trọng
├── Hàm toán học: ramp, joint_angle        dòng 92–101
├── class OneEuroFilter                    dòng 104–129  làm mượt dữ liệu
├── class TopTracker                       dòng 132–152 nhớ "vị trí cao nhất"
├── class RepCounter                       dòng 155–193 đếm rep (máy trạng thái)
├── class TwoSideCounter                   dòng 196–226 đếm riêng từng chân
├── @dataclass Pose, Metrics               dòng 229–250 "hộp" chứa dữ liệu
├── mean_point, fused_angle                dòng 253–265 hàm phụ trợ
├── legs_swapped                           dòng 268–273 phát hiện đổi nhầm chân trái/phải
├── pixels_per_meter                       dòng 276–281 đổi pixel sang mét
├── compute_metrics                        dòng 284–339 tính mọi chỉ số từ 33 điểm
├── class ExerciseAnalyzer                 dòng 342–459 "bộ não": gom tất cả lại
├── draw_skeleton, draw_hud                dòng 462–528 vẽ
├── ui_scale, draw_video_bar               dòng 531–570 tỷ lệ chữ, thanh tiến độ video
├── pick_video_file                        dòng 573–588 hộp thoại chọn video
├── ensure_model, open_source,
│   create_landmarker                      dòng 591–621 chuẩn bị
└── main()                                 dòng 624–739 vòng lặp chính
```

### C4. Import (dòng 1–20)

Dòng 1–8 là mô tả file. Các import mới so với file trước:

| Dòng | Lệnh | Để làm gì |
|---|---|---|
| 12 | `from dataclasses import dataclass` | Dùng `@dataclass` để tạo lớp chứa dữ liệu |
| 14 | `import sys` | Biết đang chạy trên hệ điều hành nào (`sys.platform`) |
| 20 | `import numpy as np` | Tính toán vector |

### C5. Hằng số (dòng 23–89)

**Dòng 27** — `DEFAULT_MODEL = Path(__file__).resolve().with_name("pose_landmarker_full.task")`: `__file__` là đường dẫn của chính file code này. `.with_name(...)` đổi tên file → kết quả là file mô hình **nằm cùng thư mục với code**, dù bạn chạy lệnh từ thư mục nào.

**Dòng 30–40** — `CONNECTIONS`: giống file trước, 35 đường nối.

**Dòng 41–42** — tập hợp các điểm bên trái và bên phải để tô màu khác nhau:
- `LEFT_POINTS = {1, 2, 3, 7, 9, 11, 13, ..., 31}`
- `RIGHT_POINTS = {4, 5, 6, 8, 10, 12, 14, ..., 32}`
- Điểm 0 (mũi) không thuộc bên nào.

**Dòng 44–49** — đặt tên dễ đọc cho số thứ tự điểm. Viết `L_KNEE` dễ hiểu hơn nhiều so với viết số `25`.

**Dòng 54–55** — `LEGS` và `OTHER_LEGS`: 8 điểm từ gối đến mũi chân của hai bên. Hai danh sách chỉ khác nhau ở chỗ đổi trái với phải, dùng để sửa khi MediaPipe gọi nhầm tên hai chân.

**Dòng 52–53** — bộ ba điểm để tính góc. Góc được đo **tại điểm giữa**:

| Hằng số | Bộ ba | Góc đo tại |
|---|---|---|
| `ELBOW_JOINTS` | (vai, **khuỷu**, cổ tay) | Khuỷu tay |
| `KNEE_JOINTS` | (hông, **gối**, cổ chân) | Đầu gối |
| `HIP_JOINTS` | (vai, **hông**, gối) | Hông (thân có thẳng hàng với đùi không) |

Mỗi hằng số có 2 bộ: bên trái và bên phải.

**Dòng 71–89** — các **thông số điều chỉnh thuật toán**. Ý nghĩa chi tiết của từng thông số có ở [Phần D](#phần-d-bảng-tra-cứu-thông-số). Tóm tắt:

| Hằng số | Giá trị | Ý nghĩa ngắn |
|---|---|---|
| `KNEE_TOP`, `KNEE_BOTTOM` | 160°, 110° | Góc gối khi đứng / khi squat sâu |
| `ELBOW_TOP`, `ELBOW_BOTTOM` | 155°, 100° | Góc khuỷu khi tay thẳng / khi hạ người |
| `SQUAT_FULL_DROP` | 0.35 | Hông tụt 35% chiều cao là squat đủ sâu |
| `PUSHUP_FULL_DROP` | 0.45 | Khoảng cách vai–tay giảm 45% là push-up đủ sâu |
| `JACK_ARMS`, `JACK_LEGS` | (-0.35, 0.25), (0.30, 0.60) | Độ cao cổ tay so với vai / khoảng cách hai cổ chân, tính bằng mét |
| `THIGH_LIFT`, `FOOT_LIFT` | (0.10, 0.50), (0.05, 0.25) | Chênh lệch độ nâng hai đùi / hai bàn chân |
| `SITUP_TOP`, `SITUP_BOTTOM` | 70°, 25° | Độ nghiêng thân khi nằm / khi ngồi dậy |
| `REP_TOP`, `REP_START`, `REP_BOTTOM` | 0.20, 0.35, 0.75 | Các mốc độ sâu để đếm rep |
| `SWAP_SPEED` | 4.0 | Cả hai chân nhanh hơn 4 m/s thì nghi là MediaPipe đổi nhầm trái/phải |
| `MIN_REP_SECONDS` | 0.4 | Rep nhanh hơn 0,4 giây bị bỏ qua (coi là nhiễu) |
| `MIN_FAST_REP_SECONDS` | 0.12 | Như trên, cho hai động tác nhanh: nhảy dang tay chân, nâng cao đùi |
| `MIN_REST_SECONDS` | 0.15 | Cùng một chân nghỉ ngắn hơn mức này thì gộp hai lần nâng làm một |
| `PLANK_ENTER`, `PLANK_EXIT` | 0.50, 0.30 | Ngưỡng vào / ra tư thế chống đẩy |
| `FLOOR_ENTER`, `FLOOR_EXIT` | 0.50, 0.30 | Ngưỡng vào / ra tư thế trên sàn |
| `POSTURE_TAU_SECONDS` | 0.25 | Độ "chậm" khi đổi tư thế |
| `HOLD_SECONDS` | 1.5 | Mất dấu người bao lâu thì xóa |
| `ACTIVE_LABEL_SECONDS` | 3.0 | Giữ nhãn động tác bao lâu sau rep cuối |

### C6. Hàm `ramp` (dòng 92–94): "thước đo 0 đến 1"

```python
def ramp(value, start, end):
    return float(np.clip((value - start) / (end - start), 0.0, 1.0))
```

Hàm này đổi một con số bất kỳ thành **một tỷ lệ từ 0 đến 1**. Ví dụ `ramp(góc_gối, 160, 110)`:

| Góc gối | Kết quả | Nghĩa |
|---|---|---|
| 175° | 0 (bị kẹp) | Đứng thẳng |
| 160° | 0 | Bắt đầu gập |
| 135° | 0.5 | Xuống được nửa đường |
| 110° | 1 | Đủ sâu |
| 90° | 1 (bị kẹp) | Rất sâu, vẫn tính là 1 |

Công thức: `(value - start) / (end - start)` là phép **nội suy tuyến tính**, rồi `np.clip` kẹp kết quả vào [0, 1]. `start` lớn hơn `end` vẫn đúng (khi đó giá trị **giảm** thì kết quả **tăng**). Hàm này được dùng ở rất nhiều chỗ, nên hiểu nó là hiểu được phần lớn code.

### C7. Hàm `joint_angle` (dòng 97–101): tính góc tại một khớp

```python
def joint_angle(a, b, c):
    u, v = a - b, c - b
    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
```

Đây là công thức lớp 10: góc giữa hai vector.

```text
     a (hông)
      \
       \  u = a - b
        \
         b (gối) ← góc đo ở đây
        /
       /  v = c - b
      /
     c (cổ chân)
```

- Dòng 99: `u` là vector từ gối đến hông, `v` là vector từ gối đến cổ chân.
- Dòng 100: `cos(góc) = (u · v) / (|u| × |v|)`. Cộng `1e-6` vào mẫu để **không bao giờ chia cho 0** (khi hai điểm trùng nhau).
- Dòng 101: `arccos` ra góc theo radian → `degrees` đổi ra độ. `clip(-1, 1)` vì sai số làm tròn có thể làm cos = 1.0000001, khiến `arccos` lỗi.

Hàm dùng được cho cả điểm 2 chiều `(x, y)` lẫn 3 chiều `(x, y, z)`.

### C8. Lớp `OneEuroFilter` (dòng 104–129): làm mượt dữ liệu rung

**Vấn đề:** dù bạn đứng yên, AI cho ra vị trí điểm hơi khác mỗi khung → khung xương rung, góc nhảy lên xuống → đếm sai.

**Cách đơn giản nhất:** lấy trung bình giữa giá trị mới và giá trị cũ. Nhưng có đánh đổi:
- Làm mượt **mạnh** → hết rung, nhưng khung xương **chạy chậm hơn** người thật (trễ).
- Làm mượt **yếu** → ít trễ, nhưng vẫn rung.

**One Euro Filter** tự điều chỉnh: **đứng yên thì làm mượt mạnh** (khử rung), **cử động nhanh thì làm mượt nhẹ** (không trễ).

| Dòng | Code | Giải thích |
|---|---|---|
| 107 | `def __init__(self, min_cutoff=1.5, beta=4.0, d_cutoff=1.0)` | 3 thông số (xem bảng dưới) |
| 109 | `self.reset()` | Đặt về trạng thái "chưa có dữ liệu" |
| 112 | `self.value, self.speed, self.time = None, None, None` | Giá trị đã lọc, tốc độ, thời điểm lần trước |
| 115–117 | `_alpha(cutoff, dt)` | Tính **hệ số pha trộn** `alpha` (0..1). `alpha` gần 1 → tin giá trị mới nhiều (ít mượt). `alpha` gần 0 → giữ giá trị cũ nhiều (rất mượt) |
| 120–122 | `if self.value is None:` | Lần đầu tiên: chưa có gì để so sánh, dùng luôn giá trị thô |
| 123 | `dt = max(t - self.time, 1e-3)` | Thời gian giữa 2 khung (tối thiểu 1 ms để tránh chia 0) |
| 124 | `speed = (raw - self.value) / dt` | Tốc độ tức thời = quãng đường / thời gian |
| 125 | `self.speed += alpha * (speed - self.speed)` | Làm mượt cả tốc độ |
| 126 | `cutoff = self.min_cutoff + self.beta * np.abs(self.speed)` | **Chìa khóa**: di chuyển càng nhanh → `cutoff` càng cao → `alpha` càng lớn → bám sát giá trị mới hơn |
| 127 | `self.value += alpha * (raw - self.value)` | Cập nhật giá trị đã lọc: tiến một phần `alpha` về phía giá trị thô |

Công thức `cũ += alpha × (mới − cũ)` có nghĩa "dịch giá trị cũ về phía giá trị mới, một đoạn bằng `alpha` phần". Với `alpha = 0.3`: đi 30% quãng đường mỗi khung.

Thông số:

| Thông số | Mặc định | Tăng lên thì | Giảm xuống thì |
|---|---|---|---|
| `min_cutoff` | 1.5 | Ít mượt khi đứng yên, rung hơn | Mượt hơn khi đứng yên, nhưng trễ hơn |
| `beta` | 4.0 | Phản ứng nhanh hơn khi cử động | Trễ hơn khi cử động nhanh |
| `d_cutoff` | 1.0 | Ước lượng tốc độ nhạy hơn (nhiễu hơn) | Ước lượng tốc độ mượt hơn |

`def __call__` (dòng 119) cho phép gọi `self.filter(raw, t)` như gọi một hàm. Bộ lọc xử lý **cả mảng 33 × 5 số cùng lúc** (mỗi điểm có 2 tọa độ ảnh + 3 tọa độ thế giới).

### C9. Lớp `TopTracker` (dòng 132–152): nhớ "vị trí cao nhất"

Ngoài góc khớp, chương trình còn đo **độ tụt**: ví dụ khi squat, hông đi xuống, khoảng cách từ cổ chân đến hông (theo chiều dọc ảnh) ngắn lại. Nhưng ngắn lại **so với cái gì**? So với lúc bạn đứng thẳng. `TopTracker` nhớ giá trị lớn nhất gần đây (lúc đứng thẳng) để so sánh.

| Dòng | Code | Giải thích |
|---|---|---|
| 135 | `DECAY_PER_SECOND = 0.02` | Giá trị đỉnh giảm dần 2% mỗi giây, để một lần đo quá cao do nhiễu dần được quên đi |
| 145 | `value = max(value, 0.01)` | Tránh giá trị ≤ 0 gây chia cho 0 |
| 146–147 | Lần đầu | Lấy luôn giá trị hiện tại làm đỉnh |
| 149 | `self.top *= 1.0 - 0.02 * (thời gian trôi qua)` | Đỉnh giảm dần theo thời gian |
| 150 | `self.top = max(self.top, value)` | Nếu giá trị mới cao hơn đỉnh → cập nhật đỉnh |
| 152 | `return 1.0 - value / self.top` | **Tỷ lệ tụt**: 0 = đang ở đỉnh, 0.3 = thấp hơn đỉnh 30% |

Ví dụ: lúc đứng, hông cao hơn cổ chân 0,80 m. Squat xuống còn 0,52 m → tụt `1 − 0.52/0.80 = 0.35` = 35%.

### C10. Lớp `RepCounter` (dòng 155–193): máy trạng thái đếm rep

**Máy trạng thái** là một cách lập trình: chương trình luôn ở **đúng một trạng thái**, và chỉ chuyển sang trạng thái khác khi thỏa điều kiện. Giống đèn giao thông: xanh → vàng → đỏ → xanh.

Đầu vào là `progress`: **độ sâu của động tác từ 0 đến 1** (0 = ở trên cùng, 1 = xuống sâu nhất). Có 4 trạng thái:

```text
            progress ≤ 0.20
WAIT_TOP ───────────────────► TOP ◄────────────────────────────┐
(chờ đứng thẳng                │                               │
 trước khi bắt đầu)            │ progress ≥ 0.35               │ progress ≤ 0.20
                               ▼                               │ → ĐẾM +1
                              DOWN ─── progress ≥ 0.75 ──► BOTTOM
                               │
                               │ progress ≤ 0.20 (lên lại khi chưa đủ sâu)
                               └──► TOP, ghi nhận "Not deep enough"
```

| Dòng | Code | Giải thích |
|---|---|---|
| 160 | `self.count = 0` | Số rep đã đếm |
| 161 | `self.last_rep_time = self.partial_time = self.end_time = -1e9` | Thời điểm rep cuối, lần "chưa đủ sâu" cuối, và lần cuối trở về đỉnh. `-1e9` = "rất lâu rồi", để lúc mới chạy không hiện thông báo |
| 162 | `self.start_time = 0.0` | Thời điểm bắt đầu đi xuống |
| 166 | `self.state = "WAIT_TOP"` | Trạng thái ban đầu |
| 170–172 | `WAIT_TOP` → `TOP` | Phải đứng ở vị trí trên trước đã. Tránh việc vừa bật chương trình khi đang ngồi xổm, đứng lên lại bị đếm 1 |
| 173–175 | `TOP` → `DOWN` | Xuống quá 35% → bắt đầu một rep, ghi lại thời điểm |
| 177–178 | `DOWN` → `BOTTOM` | Xuống quá 75% → đủ sâu |
| 179–180 | `DOWN` → `TOP` | Lên lại khi chưa đủ sâu → không đếm, ghi `partial_time` để hiện cảnh báo |
| 181–187 | `BOTTOM` → `TOP` | Lên lại vị trí trên → **đếm +1**, nhưng chỉ khi rep kéo dài ≥ 0,4 giây |
| 189–190 | `in_rep` | Đang dở một rep (ở DOWN hoặc BOTTOM) |
| 192–193 | `is_active` | Đang tập (đang ở DOWN/BOTTOM, hoặc vừa xong rep trong 3 giây) → dùng để hiện nhãn "SQUAT"/"PUSH-UP" |

**Vì sao có khoảng trống giữa 0.20 và 0.35?** Nếu chỉ dùng một ngưỡng (ví dụ 0.3), khi `progress` dao động quanh 0.3 do rung (0.29, 0.31, 0.29…), trạng thái sẽ đổi qua đổi lại liên tục. Hai ngưỡng tách nhau tạo ra **vùng đệm** chống nhiễu. Kỹ thuật này gọi là **hysteresis (trễ)**, và được dùng lại ở phần quyết định tư thế.

**`TwoSideCounter` (dòng 196–226)** — dùng cho nâng cao đùi. Nó chứa hai `RepCounter`, một cho chân trái, một cho chân phải, và cộng số rep lại. Vì sao không dùng một bộ đếm chung? Khi chạy nhanh, chân này vừa hạ thì chân kia đã lên, nên một bộ đếm chung có thể không bao giờ thấy lúc "về đỉnh". `@property` cho phép viết `counter.count` thay vì `counter.count()`, để dùng giống hệt `RepCounter`.

**Thời gian nghỉ tối thiểu (dòng 183–187)** — khi một rep kết thúc, chương trình xem trước đó đã nghỉ đủ `min_rest` giây chưa. Nếu chưa, đây thật ra vẫn là lần nâng cũ bị vài khung hình hỏng cắt làm đôi, nên không cộng thêm. Squat và push-up để `min_rest = 0`, tức là không dùng.

### C11. Các "hộp dữ liệu" `Pose` và `Metrics` (dòng 229–250)

`@dataclass` tạo lớp chỉ để **gom dữ liệu lại cho gọn**, giống một tờ phiếu có nhiều ô. Phần `: np.ndarray`, `: float` là **chú thích kiểu** (cho người đọc biết ô đó chứa gì), Python không bắt buộc.

**`Pose`** — vị trí 33 điểm sau khi làm mượt:

| Trường | Kích thước | Ý nghĩa |
|---|---|---|
| `image` | 33 × 2 | Tọa độ pixel `(x, y)` trên ảnh |
| `world` | 33 × 3 | Tọa độ 3D `(x, y, z)` tính bằng mét, gốc ở giữa hông |
| `vis` | 33 | Độ tin cậy từng điểm (0..1) |

**`Metrics`** — các chỉ số tính ra từ `Pose`:

| Trường | Ý nghĩa |
|---|---|
| `yaw` | Góc quay người: 0° = quay mặt vào camera, 90° = đứng ngang |
| `side_weight` | Mức độ tin vào góc 2D: 0 khi chính diện, 1 khi đứng ngang |
| `knee` | Góc đầu gối (độ) |
| `elbow` | Góc khuỷu tay (độ) |
| `torso` | Độ nghiêng thân: 0° = đứng thẳng, 90° = nằm ngang |
| `plank_score` | Điểm 0..1: tư thế giống chống đẩy đến mức nào |
| `floor_score` | Điểm 0..1: giống nằm ngửa / ngồi trên sàn, co gối đến mức nào |
| `jack` | Mức dang tay chân, 0..1 |
| `thighs` | Mức nâng đùi (trái, phải), mỗi bên 0..1 |
| `hip_height` | Khoảng cách dọc từ hông xuống chân trụ (mét) |
| `arm_gap` | Khoảng cách dọc từ vai xuống cổ tay (mét) |
| `knees_visible` | Có thấy ít nhất một đầu gối không |
| `legs_visible` | Có thấy chân (gối + cổ chân) không |

### C12. `mean_point` và `fused_angle` (dòng 253–265)

**`mean_point(points, a, b)`** — trung điểm của hai điểm `a` và `b`. Ví dụ `mean_point(world, L_SHOULDER, R_SHOULDER)` = điểm giữa hai vai.

**`fused_angle(pose, side_weight, joints)`** — tính một góc khớp "thông minh":

| Dòng | Code | Giải thích |
|---|---|---|
| 260 | `for a, b, c in joints:` | Lặp qua bên trái và bên phải |
| 261 | `angle_2d = joint_angle(pose.image[...])` | Góc đo trên ảnh phẳng |
| 262 | `angle_3d = joint_angle(pose.world[...])` | Góc đo trong không gian 3D |
| 263 | `side_weight * angle_2d + (1 - side_weight) * angle_3d` | **Trộn**: đứng ngang (`side_weight = 1`) → dùng 100% góc 2D. Chính diện (`0`) → 100% góc 3D. Đứng chéo → pha trộn |
| 264 | `min(vis[a], vis[b], vis[c]) ** 2 + 1e-3` | Trọng số của bên này = (độ tin cậy thấp nhất trong 3 điểm)². Bình phương để bên bị che (tin cậy thấp) gần như không ảnh hưởng. `+ 1e-3` để trọng số không bằng 0 |
| 265 | `np.average(angles, weights=weights)` | Trung bình có trọng số của bên trái và bên phải |

**Tại sao lại trộn?**
- Góc **2D** rất chính xác khi bạn **đứng ngang**, vì chuyển động nằm trong mặt phẳng ảnh. Nhưng khi bạn **quay mặt vào camera**, đùi chĩa về phía camera nên trên ảnh trông bị "co ngắn", góc đo sai.
- Góc **3D** không bị ảnh hưởng bởi hướng nhìn, nhưng chiều sâu `z` do AI **đoán** từ một camera nên khá nhiễu.

→ Dùng cái nào đáng tin hơn tùy hướng đứng.

**`legs_swapped(raw, last_raw, smooth, dt)` (dòng 268–273)** — trả lời câu hỏi "MediaPipe có vừa gọi nhầm chân trái thành chân phải không?". Hình dung bạn theo dõi hai người giống hệt nhau: nếu trong chớp mắt cả hai "nhảy" sang đúng chỗ của nhau thì gần như chắc chắn là bạn gọi nhầm tên, chứ không ai chạy nhanh thế. Hàm kiểm tra đúng hai điều đó: cả hai chân nhảy nhanh hơn `SWAP_SPEED`, **và** nếu đổi tên lại thì khớp vị trí cũ hơn gấp đôi.

**`pixels_per_meter(image, world)` (dòng 276–281)** — một mét trên cơ thể ứng với bao nhiêu pixel trên ảnh:

- Đo độ phân tán của các điểm từ vai trở xuống, một lần trên ảnh (pixel), một lần trong tọa độ 3D (mét), rồi chia cho nhau.
- Vì sao cần? Khi bạn **lùi ra xa**, người trên ảnh nhỏ lại nên khoảng cách hông → cổ chân tính bằng pixel cũng ngắn lại, trông y như đang squat. Chia cho số pixel mỗi mét thì khoảng cách trở về đơn vị mét và không đổi khi bạn đi lại.

### C13. `compute_metrics` (dòng 284–339): tính tất cả chỉ số

Đây là phần "hình học" chính. Chia thành 5 khối.

**Khối 1: Bạn đang quay hướng nào? (dòng 287–289)**

```python
across = (world[R_SHOULDER] - world[L_SHOULDER]) + (world[R_HIP] - world[L_HIP])
yaw = degrees(arctan2(|across.z|, |across.x|))
side_weight = ramp(yaw, 30.0, 60.0)
```

- `across` là vector **nằm ngang qua người**, từ vai trái sang vai phải (cộng thêm vector hông cho chắc).
- Nếu bạn quay mặt vào camera, vector này nằm dọc theo trục `x` (trái–phải của ảnh) → `yaw ≈ 0°`.
- Nếu bạn đứng ngang, vector này chĩa vào trong/ra ngoài camera (trục `z`) → `yaw ≈ 90°`.
- `side_weight = ramp(yaw, 30, 60)`: dưới 30° coi như chính diện (0), trên 60° coi như đứng ngang (1), ở giữa thì chuyển dần.

**Khối 2: Góc ba khớp (dòng 291–293)** — góc gối, khuỷu, hông theo `fused_angle`.

**Khối 3: Thân người nghiêng bao nhiêu? (dòng 295–299)**

- `torso_3d`, `torso_2d`: vector từ **giữa hông** lên **giữa vai**.
- `tilt_3d`: góc giữa vector thân với trục thẳng đứng `y` trong 3D. Công thức `arccos(|thành_phần_dọc| / độ_dài)`.
- `tilt_2d`: góc nghiêng trên ảnh, `arctan2(|dx|, |dy|)`. Thân thẳng đứng thì `dx ≈ 0` → 0°. Thân nằm ngang thì `dy ≈ 0` → 90°.
- `torso`: trộn 2D/3D như trên. **0° = đứng thẳng, 90° = nằm ngang.**

**Khối 4: Đo đạc trên ảnh (dòng 301–307)**

| Biến | Ý nghĩa |
|---|---|
| `ankle_y`, `hip_y`, `shoulder_y`, `hand_y` | Độ cao trung bình (theo pixel) của cổ chân, hông, vai, cổ tay. Nhớ: `y` càng lớn = càng **thấp** trên ảnh |
| `foot_y` | Cổ chân **thấp hơn** trong hai cổ chân (y lớn hơn) |
| `shoulder_px` | Bề rộng vai tính bằng pixel |
| `scale` | "Thước đo kích thước người" = max(bề rộng vai, chiều dài thân). Chia cho `scale` để kết quả **không phụ thuộc** việc bạn đứng gần hay xa camera |

**Khối 5: Điểm plank (dòng 309–313)** — trả lời câu hỏi "người này có đang ở tư thế chống đẩy không?" bằng 4 dấu hiệu, mỗi dấu hiệu là số 0..1:

| Dấu hiệu | Công thức | Bằng 1 khi |
|---|---|---|
| `torso_flat` (thân nằm ngang) | `ramp(torso, 45, 65)` | Thân nghiêng ≥ 65° |
| `hands_on_floor` (tay chống sàn) | `ramp((foot_y − hand_y) / scale, 0.6, 0.25)` | Tay ngang tầm với bàn chân (cùng chạm sàn). Khi đứng, tay cao hơn chân rất nhiều → 0 |
| `body_flat` (người "dẹt" khi nhìn chính diện) | `ramp((ankle_y − shoulder_y) / shoulder_px, 2.2, 1.4) × (1 − side_weight)` | Khi chống đẩy **quay mặt vào camera**, khoảng cách dọc vai → cổ chân trên ảnh rất ngắn so với bề rộng vai. Chỉ áp dụng khi nhìn chính diện, nên nhân với `(1 − side_weight)` |
| `body_line` (người thẳng hàng) | `ramp(hip, 100, 130)` | Góc hông ≥ 130°: vai–hông–gối gần thẳng hàng |

```python
plank_score = (0.40 * torso_flat + 0.25 * hands_on_floor + 0.35 * body_flat) * (0.4 + 0.6 * body_line)
```

- Ba dấu hiệu đầu được **cộng có trọng số** (40% + 25% + 35% = 100%).
- Rồi **nhân** với hệ số từ 0.4 đến 1.0 theo `body_line`. Người gập hông (ví dụ cúi người nhặt đồ) bị giảm điểm mạnh, tránh nhầm với chống đẩy.

**Khối 6: Có thấy chân không? (dòng 315–318)** — `legs_visible` đúng nếu **ít nhất một bên** có gối và cổ chân với độ tin cậy ≥ 0.35, và gối nằm trong khung hình. Squat bắt buộc phải thấy chân thì mới bắt đầu đếm. `any(knees)` chỉ cần thấy gối, dùng để theo dõi nốt một rep đang dở. Dòng 318 tính `unit`, số pixel mỗi mét.

**Dòng 338–339** — đóng gói tất cả vào `Metrics` và trả về. `hip_height = (foot_y − hip_y) / unit` (squat → nhỏ lại), `arm_gap = (hand_y − shoulder_y) / unit` (push-up hạ người → vai gần tay hơn → nhỏ lại). Dùng `foot_y` (chân trụ) chứ không dùng trung bình hai cổ chân, vì khi nhấc một chân lên thì trung bình bị kéo lên theo, trông như hông vừa hạ xuống.

**Khối 7: Số đo cho ba động tác còn lại (dòng 321–336)**

- `level` là độ cao của cả 33 điểm **so với hông**, tính bằng mét: số dương là cao hơn hông, số âm là thấp hơn. Cũng trộn 2D và 3D như góc khớp.
- `floor_score`: hai gối cao hơn hông **nhân** với hông gần ngang mức bàn chân. Nhân nghĩa là thiếu một trong hai thì điểm bằng 0.
- `jack`: **trung bình** của tay và chân. Chỉ giơ tay mà không dang chân thì tối đa được 0.5, chưa tới mức đáy 0.75 nên không đếm.
- `thighs`: so hai đùi với nhau. Squat nâng cả hai đùi như nhau nên hiệu bằng 0. Lấy **giá trị nhỏ hơn** (`min`) giữa độ nâng đùi và độ nhấc bàn chân, nên chùng chân (bàn chân vẫn chạm sàn) không bị tính.

### C14. Lớp `ExerciseAnalyzer` (dòng 342–459): bộ não của chương trình

**`__init__` (dòng 345–352)** — tạo các bộ phận:

| Thuộc tính | Là gì |
|---|---|
| `self.filter` | Bộ lọc làm mượt |
| `self.counters` | Từ điển: mỗi động tác một bộ đếm rep riêng |
| `self.hip_top`, `self.arm_top` | Hai bộ nhớ đỉnh (cho squat và push-up) |
| `self.pose`, `self.metrics` | Dữ liệu khung hình gần nhất |
| `self.last_raw` | Tọa độ chưa làm mượt của khung trước, để phát hiện đổi nhầm chân |
| `self.plank_avg`, `self.floor_avg` | Điểm plank và điểm nằm sàn đã làm mượt theo thời gian |
| `self.posture` | Tư thế hiện tại: `"UNKNOWN"`, `"UPRIGHT"`, `"PLANK"`, `"FLOOR"` |
| `self.last_seen` | Lần cuối thấy người |
| `self.tracking_lost` | Có đang mất dấu người không |

**`reset_counts` (dòng 355–358)** — khi bấm R: tạo bộ đếm mới (về 0).

**`counts`, `summary`, `current`, `progress` (dòng 360–374)** — các hàm để phần hiển thị hỏi kết quả: số rep từng động tác, dòng chữ tổng kết, động tác đang tập, và độ sâu của động tác đó.

**`_extract_pose` (dòng 376–386)** — lấy dữ liệu từ kết quả MediaPipe:

- Dòng 377–380: tạo mảng `raw` kích thước 33 × 5. Mỗi hàng là `[x_ảnh, y_ảnh, x_3D, y_3D, z_3D]`. `zip(...)` ghép từng điểm 2D với điểm 3D tương ứng.
  - Vì sao `x * width / height`? Tọa độ `x` và `y` chuẩn hóa theo chiều rộng và chiều cao **khác nhau** (ảnh 1280 × 720 thì 1 đơn vị x = 1280 px còn 1 đơn vị y = 720 px). Nhân `x` với tỷ lệ khung hình để cả `x` và `y` cùng đơn vị "chiều cao ảnh", giúp bộ lọc xử lý đều hai trục.
- Dòng 381: độ tin cậy = min(visibility, presence).
- Dòng 382–384: nếu hai chân bị gọi nhầm tên thì đổi lại, rồi nhớ khung này để so với khung sau. Phải làm **trước** khi làm mượt, nếu không bộ lọc sẽ trộn hai chân vào nhau.
- Dòng 385: làm mượt toàn bộ.
- Dòng 386: `smooth[:, :2] * height` → đổi 2 cột đầu ra pixel; `smooth[:, 2:]` → 3 cột sau là tọa độ 3D. `.copy()` tạo bản sao riêng để lần lọc sau không ghi đè.

**`_update_posture` (dòng 388–410)** — quyết định tư thế:

- Dòng 389–394: làm mượt `plank_score` và `floor_score` theo thời gian, `alpha = 1 − e^(−dt/τ)` với `τ = 0.25` giây. Công thức này cho kết quả như nhau dù FPS cao hay thấp. Nghĩa là: điểm plank phải **duy trì** khoảng 0,25 giây trở lên mới làm đổi tư thế, một khung hình nhiễu không đủ.
- Dòng 397–405: **hysteresis** giống phần đếm rep:
  - xét `FLOOR` trước: vào khi `floor_avg ≥ 0.50`, ra khi xuống dưới 0.30. Phải xét trước vì nằm ngửa cũng có thân nằm ngang giống plank;
  - `plank_avg ≥ 0.50` → `PLANK`;
  - `plank_avg ≤ 0.30`, hoặc trước đó không phải PLANK → `UPRIGHT` (nếu thấy chân) hoặc `UNKNOWN`;
  - Ở giữa 0.30 và 0.50 mà đang PLANK → **giữ nguyên** PLANK.
  - Dòng 403–405: đang dở một rep squat hoặc nâng đùi mà cổ chân ra khỏi khung hình thì vẫn giữ `UPRIGHT`, miễn là còn thấy gối. Nếu không có dòng này, rep đang tập sẽ bị xóa.
- Dòng 406–410: nếu tư thế vừa thay đổi → đặt lại mọi máy trạng thái và bộ nhớ đỉnh (bắt đầu lại từ đầu với tư thế mới). Số rep đã đếm **không** bị xóa.

**`_update_reps` (dòng 412–433)** — tính độ sâu và đếm:

- Dòng 413: `angle_weight = 0.5 + 0.3 * side_weight`. Độ sâu được tính từ **hai nguồn**: góc khớp và độ tụt. Khi đứng ngang thì tin góc nhiều hơn (80%), khi chính diện thì chia đôi (50/50).
- Dòng 414–417: nếu điểm plank tức thời mâu thuẫn với tư thế (ví dụ đang UPRIGHT mà điểm plank đã lên cao, tức là đang chuyển sang nằm) → **tạm không đếm** khung này.
- Dòng 418–423: tư thế đứng → theo dõi **cùng lúc** squat, nhảy dang tay chân và nâng cao đùi. Squat dùng góc gối + độ tụt của hông. Dòng 421 giới hạn điểm góc gối không vượt quá độ tụt + 0.5: khi bạn **nâng cao đùi**, gối gập sâu nhưng hông không hạ, nên không được tính là squat.
- Dòng 424–427: tư thế chống đẩy → push-up: dùng góc khuỷu + độ giảm khoảng cách vai–tay.
- Dòng 428–429: trên sàn → gập bụng: chỉ cần độ nghiêng thân.
- Dòng 430–431: tư thế không rõ → không đếm.
- Squat và push-up trộn hai nguồn: `progress = angle_weight × theo_góc + (1 − angle_weight) × theo_độ_tụt`.
- Dòng 432–433: đưa từng giá trị vào máy trạng thái của động tác tương ứng.
- Dòng 434–435: đang nhấc một chân lên cao thì không thể là squat → đặt lại bộ đếm squat.

**`update` (dòng 437–451)** — được gọi **mỗi khung hình**:

- Dòng 438–444: **không thấy người**:
  - đánh dấu `tracking_lost = True`;
  - nếu mất quá 1,5 giây → xóa hết (về `UNKNOWN`, đặt lại bộ lọc);
  - nếu chưa quá 1,5 giây → **giữ nguyên khung xương cũ** (để không chớp tắt khi bạn xoay người).
- Dòng 445–451: **thấy người** → chạy lần lượt: lấy điểm → tính chỉ số → quyết định tư thế → đếm.

**`label` (dòng 453–459)** — chọn chữ và màu hiển thị:

| Điều kiện | Nhãn | Màu |
|---|---|---|
| Chưa thấy ai | `NO PERSON` | Đỏ |
| PLANK + đang tập | `PUSH-UP` | Xanh lá |
| PLANK + chưa tập | `PLANK - READY` | Vàng |
| UPRIGHT + đang tập | `SQUAT`, `JUMPING JACK` hoặc `HIGH KNEES` | Xanh lá |
| UPRIGHT + chưa tập | `STANDING - READY` | Vàng |
| FLOOR + đang tập | `SIT-UP` | Xanh lá |
| FLOOR + chưa tập | `ON FLOOR - READY` | Vàng |
| Không thấy chân | `NEED FULL BODY` | Cam |

### C15. Vẽ: `draw_skeleton` và `draw_hud` (dòng 462–528)

**`draw_skeleton`** — vẽ khung xương:

- Dòng 464: `size = max(1, round(ui_scale(frame)))`. Ảnh càng lớn, nét vẽ càng dày, để nhìn đều nhau ở mọi độ phân giải (xem `ui_scale` bên dưới).
- Dòng 465: đổi tọa độ thành số nguyên (pixel).
- Dòng 467–468: hàm con `shade`: điểm tin cậy dưới 0.5 thì màu **tối đi còn 55%**. Điểm đó vẫn được vẽ (không bao giờ ẩn), chỉ mờ hơn.
- Dòng 470–479: vẽ 35 đường:
  - cả hai đầu bên trái → **cam** `(0, 140, 255)`;
  - cả hai đầu bên phải → **xanh dương nhạt** `(255, 180, 0)`;
  - nối giữa hai bên (vai–vai, hông–hông, đầu) → **trắng**;
  - tin cậy cao: dày `3 × size`, thấp: dày `2 × size`.
- Dòng 481–483: vẽ 33 chấm: chấm đỏ tô kín, viền trắng dày 1.

**`draw_hud`** — vẽ bảng thông tin (HUD = Head-Up Display) ở góc trên trái:

- Dòng 488: `size = ui_scale(frame)`, hệ số co giãn.
- Dòng 489–492: vẽ **khung đen trong suốt**: chép ảnh ra `overlay`, tô hình chữ nhật đen lên bản chép, rồi `cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)` trộn 55% bản đen với 45% ảnh gốc → nền đen mờ, vẫn thấy hình phía sau.
- Dòng 494–497: hàm con `text(nội_dung, hàng, cỡ, màu, độ_đậm, cột)` để viết chữ gọn hơn.
- Dòng 504: phân loại hướng nhìn: `yaw < 30` → `FRONT`, `< 60` → `OBLIQUE` (chéo), còn lại → `SIDE`.
- Dòng 508–522: viết lần lượt nhãn, hướng nhìn, số rep của 5 động tác (động tác đang tập có màu xanh lá), các góc, độ sâu, FPS.
- Dòng 514–521: **thanh tiến trình**: khung trắng, phần xanh lá dài theo `progress`.
- Dòng 524–528: dòng cảnh báo cuối: "Tracking lost" (đang mất dấu) hoặc "Not deep enough" (rep squat, push-up hoặc gập bụng vừa rồi chưa đủ sâu, hiện trong 1,5 giây).

**`ui_scale`** (dòng 531–534) — hệ số co giãn chung cho chữ và nét vẽ: `min(chiều_cao / 720, chiều_rộng / 960)`. Với ảnh nằm ngang (webcam, phần lớn video) kết quả giống hệt `chiều_cao / 720`. Với video **quay dọc** bằng điện thoại (ví dụ 720 × 1280), nếu chỉ tính theo chiều cao thì bảng thông tin to gần kín bề ngang; lấy thêm chiều rộng vào giúp chữ nhỏ lại vừa khung.

**`draw_video_bar`** (dòng 537–570) — chỉ dùng trong chế độ video, vẽ một thanh ở đáy khung hình:

- Dòng 541–543: nền đen trong suốt, cùng cách làm với bảng thông tin.
- Dòng 545–546: hàm con `clock` đổi số giây thành `phút:giây`, ví dụ `75` → `01:15`.
- Dòng 548–553: chữ trạng thái bên phải: `END` (hết video, màu vàng), `PAUSED` (đang tạm dừng, màu vàng), hoặc nhắc phím tắt khi đang phát.
- Dòng 554–556: chữ bên trái: thời gian đã phát / tổng thời lượng = `số_khung / FPS`.
- Dòng 565–570: thanh tiến độ nằm giữa hai dòng chữ: vạch xám là cả video, phần xanh lá là đoạn đã phát.

**`pick_video_file`** (dòng 573–588) — mở hộp thoại chọn file của Windows bằng thư viện `tkinter` (có sẵn trong Python). `import` nằm **bên trong** hàm để chạy webcam không cần đến thư viện này. `root.withdraw()` giấu cửa sổ trống của `tkinter`, chỉ hiện hộp thoại. Bấm Cancel thì trả về chuỗi rỗng `""`.

### C16. Hàm chuẩn bị (dòng 591–621)

**`ensure_model`** — có file mô hình rồi thì thôi, chưa có thì tải về.

**`open_source(source)`** — mở nguồn hình ảnh:
- `source.isdigit()`: nếu là chữ số (`"0"`, `"1"`) → webcam; nếu không → đường dẫn file video.
- Dòng 603: trên Windows (`sys.platform == "win32"`) dùng `cv2.CAP_DSHOW` (DirectShow) để mở webcam nhanh hơn. Không được thì thử cách mặc định (dòng 604–605).
- Dòng 606–607: yêu cầu độ phân giải 1280 × 720 (webcam không hỗ trợ thì nó tự chọn mức gần nhất).
- Dòng 608: `BUFFERSIZE = 1`: chỉ giữ 1 khung trong bộ đệm, để luôn lấy **ảnh mới nhất**, giảm độ trễ.
- Trả về `(capture, True/False)`: `True` nghĩa là webcam.

**`create_landmarker`** — giống cấu hình ở `pose_video.py`, nhưng 3 ngưỡng tin cậy hạ xuống **0.3** (thay vì 0.5). Lý do: tư thế chống đẩy hoặc đứng ngang khó nhận diện hơn; hạ ngưỡng giúp MediaPipe **không bỏ mất người** dễ dàng. Đổi lại có thể nhận nhầm nhiều hơn một chút.

### C17. `main()` (dòng 624–739): vòng lặp chính

**Dòng 625–633** — tham số dòng lệnh:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--source` | `"0"` | Webcam số mấy (`0` là webcam mặc định), hoặc đường dẫn file video |
| `--video` | tắt | Chế độ video. `nargs="?"` nghĩa là đường dẫn có cũng được, không có cũng được: gõ `--video` trơn thì giá trị là `const=""` (chuỗi rỗng) → mở hộp thoại chọn file |
| `--speed` | `1.0` | Tốc độ phát video: `1` = thời gian thực, `2` = nhanh gấp đôi, `0` = nhanh nhất có thể |
| `--model` | file cạnh code | Đường dẫn mô hình |
| `--no-mirror` | tắt | `action="store_true"`: có gõ `--no-mirror` thì bằng `True`. Bật lên để **không** lật ảnh |

**Dòng 635–643** — chọn nguồn hình: có `--video` thì dùng đường dẫn đó, hoặc hỏi bằng hộp thoại (bấm Cancel → báo lỗi `No video selected`). File không tồn tại hoặc `--speed` âm thì báo lỗi ngay, trước khi tải mô hình.

**Dòng 645–648** — tải mô hình, lỗi mạng (`OSError`) thì báo lỗi.

**Dòng 650–657** — mở camera/video và lấy thông tin video:

- `video_fps`: số khung hình mỗi giây. Đọc ra giá trị lạ (0 hoặc trên 240) thì dùng 30.
- `total_frames`: tổng số khung hình, dùng cho thanh tiến độ.
- `frame_delay = 1 / (FPS × speed)`: mỗi khung hình cần hiện trên màn hình bao lâu. Ví dụ video 25 FPS, `speed = 1` → 0,04 giây (40 ms). Webcam thì bằng 0 vì webcam tự cho khung mới đúng nhịp.

**Dòng 659–671** — tạo bộ phân tích, cửa sổ, các biến thời gian, và 3 biến mới cho chế độ video:

- `paused`, `ended`: đang tạm dừng? đã hết video?
- `shown`: khung hình đã vẽ gần nhất. Khi tạm dừng hoặc hết video, chương trình không đọc khung mới mà hiển thị lại `shown`.
- `time_offset`: khi phát lại video, thời gian video quay về 0, nhưng MediaPipe đòi dấu thời gian **luôn tăng**. Nên mỗi lần phát lại, cộng thêm thời lượng đã phát (+1 giây) vào `time_offset`.

**Dòng 675–734** — vòng lặp, mỗi vòng một khung hình:

| Dòng | Việc làm |
|---|---|
| 676 | Ghi lại thời điểm bắt đầu vòng, để lát nữa tính còn phải chờ bao lâu |
| 677–678 | Chỉ đọc khung hình mới khi **không** tạm dừng và **chưa** hết video |
| 679–682 | Rút webcam thì dừng. Video không đọc được khung nào thì cũng dừng |
| 683–684 | Hết video: **không thoát**, đặt `ended = True`, in số rep ra console |
| 686–687 | `cv2.flip(frame, 1)`: lật ngang (số `1` = lật theo trục dọc) để như soi gương, chỉ với webcam |
| 689–690 | Tính thời gian `t` (giây): webcam dùng **đồng hồ thật**, video dùng **số khung / FPS** |
| 691–692 | Dấu thời gian mili giây (cộng `time_offset`), đảm bảo **luôn tăng** (MediaPipe yêu cầu), nếu trùng thì cộng thêm 1 |
| 694–696 | Đổi màu → gói ảnh → chạy AI |
| 698–699 | Đưa kết quả cho bộ não phân tích |
| 701–702 | Tính FPS làm mượt: `0.9 × cũ + 0.1 × mới` |
| 703–705 | Vẽ bảng thông tin, rồi vẽ khung xương (nếu có người) |
| 706–707 | Tăng số khung, lưu khung đã vẽ vào `shown` |
| 709–713 | Video: chép `shown` ra bản mới, vẽ thanh tiến độ lên bản chép (để khung gốc không bị vẽ chồng nhiều lần khi tạm dừng), rồi hiển thị |
| 715–718 | Tính thời gian chờ `wait_ms`: đang phát thì chờ **phần còn lại** của `frame_delay` (xử lý mất 20 ms, cần 40 ms → chờ thêm 20 ms) để video chạy đúng tốc độ thật. Tạm dừng / hết video thì chờ 30 ms |
| 719–721 | Đọc phím: `q` hoặc ESC (27), hoặc bấm nút X đóng cửa sổ (`getWindowProperty < 1`) → thoát |
| 722–723 | Webcam: phím `r` → đặt lại bộ đếm |
| 724–731 | Video: phím `r` → mở lại video từ đầu, tạo bộ phân tích mới (số rep về 0), bỏ trạng thái tạm dừng / hết video |
| 732–734 | Video: phím Space (`ord(" ")`) → đảo trạng thái tạm dừng |

**Dòng 735–737** — `finally`: luôn giải phóng camera và đóng cửa sổ, kể cả khi có lỗi.

**Dòng 739** — in tổng kết ra màn hình console.

---

## Phần D. Bảng tra cứu thông số

### D1. Thông số đếm động tác (`exercise_counter.py`, dòng 71–89)

| Thông số | Mặc định | Ý nghĩa | Tăng lên → | Giảm xuống → |
|---|---|---|---|---|
| `KNEE_TOP` | 160° | Góc gối được coi là "đứng thẳng" (độ sâu 0) | Phải đứng thẳng hơn mới tính là về đỉnh | Dễ về đỉnh hơn |
| `KNEE_BOTTOM` | 110° | Góc gối được coi là "squat đủ sâu" (độ sâu 1) | **Dễ** đạt đáy hơn (squat nông vẫn đếm) | **Khó** hơn, phải squat sâu hơn |
| `ELBOW_TOP` | 155° | Góc khuỷu được coi là "tay thẳng" | Phải duỗi tay thẳng hơn | Dễ hơn |
| `ELBOW_BOTTOM` | 100° | Góc khuỷu được coi là "hạ người đủ sâu" | Dễ đạt đáy hơn | Phải hạ sâu hơn |
| `SQUAT_FULL_DROP` | 0.35 | Hông tụt bao nhiêu phần so với lúc đứng thì tính là đáy | Phải squat sâu hơn | Dễ hơn |
| `PUSHUP_FULL_DROP` | 0.45 | Khoảng cách vai–tay giảm bao nhiêu phần thì tính là đáy | Phải hạ sâu hơn | Dễ hơn |
| `JACK_ARMS` | -0.35, 0.25 m | Cổ tay so với vai: số đầu là buông tay, số sau là giơ qua đầu | Số sau lớn hơn → phải giơ cao hơn | Dễ hơn |
| `JACK_LEGS` | 0.30, 0.60 m | Khoảng cách hai cổ chân: khép / dang | Số sau lớn hơn → phải dang rộng hơn | Dễ hơn |
| `THIGH_LIFT` | 0.10, 0.50 | Chênh lệch độ nâng hai đùi (1 = đùi nằm ngang) | Số sau lớn hơn → phải nâng cao hơn | Dễ hơn |
| `FOOT_LIFT` | 0.05, 0.25 m | Bàn chân phải nhấc cao hơn chân kia bao nhiêu | Phải nhấc cao hơn | Dễ nhầm với chùng chân |
| `SITUP_TOP` | 70° | Thân nghiêng bao nhiêu thì coi là đã nằm | Phải nằm phẳng hơn | Dễ hơn |
| `SITUP_BOTTOM` | 25° | Thân nghiêng bao nhiêu thì coi là đã ngồi dậy hẳn | **Dễ** hơn (gập nửa chừng cũng đếm) | Phải ngồi thẳng hơn |
| `REP_TOP` | 0.20 | Độ sâu ≤ mức này = "đã về đỉnh" | Không cần lên hết cũng tính | Phải lên gần hết |
| `REP_START` | 0.35 | Độ sâu ≥ mức này = "bắt đầu rep" | Phải xuống nhiều hơn mới tính là bắt đầu | Nhạy hơn |
| `REP_BOTTOM` | 0.75 | Độ sâu ≥ mức này = "đã đủ sâu" | Khắt khe hơn | Dễ dãi hơn |
| `MIN_REP_SECONDS` | 0.4 s | Rep ngắn hơn thời gian này bị bỏ qua | Lọc nhiễu tốt hơn, nhưng có thể bỏ sót rep nhanh | Đếm được rep rất nhanh, nhưng dễ đếm nhầm do rung |
| `MIN_FAST_REP_SECONDS` | 0.12 s | Như trên, cho nhảy dang tay chân và nâng cao đùi | Bỏ sót khi tập nhanh | Dễ đếm nhầm do rung |
| `MIN_REST_SECONDS` | 0.15 s | Cùng một chân nghỉ ngắn hơn mức này thì hai lần nâng gộp làm một | Nâng đùi nhanh có thể bị sót | Dễ đếm dư khi MediaPipe bị nhiễu |
| `SWAP_SPEED` | 4.0 m/s | Hai chân nhanh hơn mức này thì xét đổi nhầm trái/phải | Dễ bỏ sót lỗi đổi nhầm | Có thể nhầm chuyển động thật thành lỗi |
| `PLANK_ENTER` | 0.50 | `plank_avg` vượt mức này → chuyển sang PLANK | Khó vào PLANK hơn | Dễ vào hơn (dễ nhầm) |
| `PLANK_EXIT` | 0.30 | `plank_avg` dưới mức này → thoát PLANK | Dễ thoát hơn | Khó thoát hơn |
| `FLOOR_ENTER`, `FLOOR_EXIT` | 0.50, 0.30 | Giống hai dòng trên, cho tư thế trên sàn | Khó vào / dễ thoát | Dễ vào / khó thoát |
| `POSTURE_TAU_SECONDS` | 0.25 s | Độ chậm khi đổi tư thế | Ổn định hơn nhưng phản ứng chậm | Nhanh nhưng dễ nhảy nhầm |
| `HOLD_SECONDS` | 1.5 s | Giữ khung xương cũ bao lâu khi mất dấu | Giữ lâu hơn | Xóa sớm hơn |
| `ACTIVE_LABEL_SECONDS` | 3.0 s | Giữ nhãn động tác bao lâu sau rep cuối | Nhãn hiện lâu hơn | Nhanh trở về "READY" |

> Quy tắc: luôn giữ `REP_TOP < REP_START < REP_BOTTOM`, `PLANK_EXIT < PLANK_ENTER` và `FLOOR_EXIT < FLOOR_ENTER`. Nếu đảo ngược, máy trạng thái sẽ hoạt động sai.

### D2. Thông số bên trong các hàm

| Thông số | Ở đâu | Giá trị | Ý nghĩa |
|---|---|---|---|
| `min_cutoff`, `beta`, `d_cutoff` | `OneEuroFilter` (dòng 107) | 1.5, 4.0, 1.0 | Độ mượt (xem C8) |
| `DECAY_PER_SECOND` | `TopTracker` (dòng 135) | 0.02 | Đỉnh giảm 2%/giây |
| `30.0, 60.0` | `side_weight` (dòng 289) | – | Dưới 30° = chính diện, trên 60° = đứng ngang |
| `45.0, 65.0` | `torso_flat` (dòng 309) | – | Thân nghiêng từ 45° bắt đầu tính là nằm, 65° là nằm hẳn |
| `0.6, 0.25` | `hands_on_floor` (dòng 310) | – | Ngưỡng chênh lệch độ cao tay–chân |
| `2.2, 1.4` | `body_flat` (dòng 311) | – | Ngưỡng tỷ lệ chiều dọc thân / bề rộng vai |
| `100.0, 130.0` | `body_line` (dòng 312) | – | Góc hông từ gập đến thẳng |
| `0.40, 0.25, 0.35` | `plank_score` (dòng 313) | – | Trọng số của 3 dấu hiệu plank |
| `0.4 + 0.6 × ...` | `plank_score` (dòng 313) | – | Người gập hông giữ lại tối thiểu 40% điểm |
| `0.35` | `knees`, `ankles` (dòng 315–316) | – | Độ tin cậy tối thiểu để coi là thấy gối, cổ chân |
| `0.5` | `by_angle` của squat (dòng 421) | – | Góc gối được vượt độ tụt của hông tối đa bao nhiêu |
| `0.5 + 0.3 × side_weight` | `angle_weight` (dòng 413) | 0.5 → 0.8 | Tỷ lệ tin góc khớp so với độ tụt |
| `0.5` | `shade` (dòng 468) | – | Dưới mức này điểm bị vẽ mờ |
| `0.55` | `shade` (dòng 468) | – | Mức độ sáng còn lại của điểm mờ |
| `0.55, 0.45` | `addWeighted` (dòng 492) | – | Độ đậm của nền đen bảng thông tin |
| `1280, 720` | `open_source` (dòng 606–607) | – | Độ phân giải webcam yêu cầu |
| `0.3` × 3 | `create_landmarker` (dòng 617–619) | – | Ngưỡng tin cậy của MediaPipe (xem B2) |
| `0.9, 0.1` | Tính FPS (dòng 701) | – | Hệ số làm mượt con số FPS |

### D3. Các số "kỹ thuật" thường gặp

| Số | Ý nghĩa |
|---|---|
| `1e-6`, `1e-3` | Số rất nhỏ, cộng vào để **tránh chia cho 0** |
| `-1e9` | "Rất lâu trong quá khứ" |
| `27` | Mã phím ESC |
| `32` | Mã phím Space |
| `0xFF` | 255, dùng để lấy 8 bit cuối của mã phím |
| `-1` (độ dày) | Tô kín hình |
| `720` | Chiều cao chuẩn để co giãn kích thước nét vẽ |

---

## Phần E. Tự thực hành

Cách học nhanh nhất là **sửa một con số, chạy lại và quan sát**. Trước khi sửa, hãy chép một bản dự phòng của file.

1. **Đổi màu khung xương.** Trong [pose_video.py:45](pose_video.py:45), đổi `(255, 255, 0)` thành `(0, 255, 0)`. Chạy lại: khung xương thành màu gì? (Gợi ý: nhớ thứ tự BGR.)
2. **Ngưỡng hiển thị điểm.** Chạy `python pose_video.py --input input.mp4 --visibility 0.9`. Có điểm nào bị biến mất không? Vì sao?
3. **Squat dễ hơn.** Trong [exercise_counter.py:69](exercise_counter.py:69), đổi `KNEE_BOTTOM` từ `110.0` thành `130.0`. Squat nông thử: giờ có được đếm không?
4. **Quan sát góc.** Chạy `exercise_counter.py`, đứng ngang rồi quay mặt vào camera. Xem dòng `View:` trên màn hình đổi từ `SIDE` sang `FRONT` thế nào.
5. **In thêm thông tin.** Thêm dòng sau vào cuối hàm `update` của `ExerciseAnalyzer` (sau dòng 451, cùng mức thụt lề với dòng 451):

   ```python
   print(f"posture={self.posture} plank={self.metrics.plank_score:.2f} progress={self.progress(t):.2f}")
   ```

   Chạy lại và xem các con số thay đổi thế nào khi bạn chuyển từ đứng sang chống đẩy.

### Lộ trình học tiếp

1. **Python cơ bản:** biến, if/for/while, hàm, list/dict, class. Tài liệu chính thức: docs.python.org/3/tutorial.
2. **NumPy:** mảng, phép toán vector.
3. **OpenCV:** đọc ảnh/video, vẽ, chuyển màu.
4. **MediaPipe:** đọc trang hướng dẫn Pose Landmarker trên ai.google.dev.
5. Đọc lại [README.md](README.md) phần 5 (thuật toán chi tiết) khi đã quen.
