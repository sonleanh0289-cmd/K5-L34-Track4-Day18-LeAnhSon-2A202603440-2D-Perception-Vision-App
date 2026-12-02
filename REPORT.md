# Traffic Monitor & Emergency Vehicle Alert

## 1. Ý tưởng
Ứng dụng giám sát mật độ giao thông và cảnh báo xe ưu tiên (**Traffic Monitor & Emergency Vehicle Alert**) dành cho nhân viên trực cổng, điều phối giao thông hoặc quản lý bãi xe/tuyến đường nội khu. Từ ảnh hoặc video camera giao thông, ứng dụng nhận diện 5 loại phương tiện (`Ambulance`, `Bus`, `Car`, `Motorcycle`, `Truck`), quy đổi sang **chỉ số tải giao thông PCU** (*Passenger Car Unit*) để phân loại mức độ **Thông thoáng / Đông đúc / Ùn tắc**, đồng thời phát **cảnh báo ưu tiên khi có xe cứu thương** (kèm bộ lọc chống nhấp nháy theo chuỗi frame trên video).

Chỉ số mục tiêu trên tập test chưa thấy để ứng dụng dùng được:
- **Recall của lớp `Ambulance` ≥ 0.80** (ưu tiên không bỏ sót xe cứu thương cần nhường đường).
- **Overall mAP50 ≥ 0.65** và **Precision ≥ 0.70** tại ngưỡng đã chốt trên `val` để việc đếm xe và tính tải PCU đủ tin cậy.
- **Tốc độ xử lý trên CPU laptop < 100 ms/ảnh** để có thể chạy trực tiếp không cần GPU rời.

## 2. Dữ liệu (data card)
- **Nguồn dữ liệu & license (phần tải về + phần tự tuyển chọn & gán nhãn):**
  - **Phần tải về (nền):** Bộ `abdallahwagih/cars-detection` trên Kaggle (https://www.kaggle.com/datasets/abdallahwagih/cars-detection), giấy phép **Apache 2.0**, gồm 1,254 file ảnh/nhãn YOLO cho 5 lớp (`Ambulance`, `Bus`, `Car`, `Motorcycle`, `Truck`).
  - **Phần tự tuyển chọn & gán nhãn bổ sung (`dataset_custom/`, 14 ảnh, 64 boxes):** Tuyển chọn thêm **14 ảnh giao thông đường phố thực tế** (nhiều bối cảnh đường phố Việt Nam: xe khách, ô tô VinFast/sedan, xe máy xen kẽ, đường cao tốc hoàng hôn, và 1 cảnh ban đêm). Quy trình gán nhãn: tạo nhãn nháp bằng `yolo26n.pt` (COCO) qua [src/autolabel_custom.py](src/autolabel_custom.py), sau đó **rà soát từng ảnh bằng mắt và sửa thủ công 6 lỗi nhãn nháp** trong [src/finalize_custom_data.py](src/finalize_custom_data.py) (xóa box `Truck` trùng trên limousine `13.jpg`, xóa 2 box báo nhầm `2.jpg`/`9.jpg`, sửa `Car → Motorcycle` trên `5.jpg`, sửa `Truck → Car` trên `4.jpg`, thêm 1 `Car` bị bỏ sót trên `11.jpg`). Ảnh xác minh nhãn sau chỉnh sửa lưu tại [docs/custom-label-check.png](docs/custom-label-check.png).
- **Soát dữ liệu, chống rò rỉ và cách chia `train / val / test`:**
  - Khi kiểm tra bộ Kaggle gốc bằng [src/prepare_dataset.py](src/prepare_dataset.py), phát hiện mỗi ảnh gốc đều có **2 bản sao Roboflow augmentation** (hậu tố `.rf.<hash>`) ở cả `train`, `valid` lẫn `test`. Script gom theo **ID nguồn gốc** và loại bỏ hoàn toàn 627 bản sao trùng (439 `train`, 125 `val`, 63 `test`), chuẩn hóa xoay EXIF, và kiểm tra 100% tọa độ YOLO trong `[0, 1]`.
  - 14 ảnh bổ sung (14 cảnh/nguồn độc lập) được chia tách biệt theo cảnh vào `6 train / 2 val / 6 test`, đảm bảo **0 nguồn ảnh trùng chéo giữa 3 tập (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`)**.
  - **Thống kê bộ sạch cuối cùng** (log tại [docs/dataset-audit.txt](docs/dataset-audit.txt), lưới kiểm tra nhãn tại [docs/label-check.png](docs/label-check.png) và [docs/custom-label-check.png](docs/custom-label-check.png)):
    - `train`: **445 ảnh** (`6 custom + 439 kaggle`) · 863 boxes (`Ambulance=85, Bus=99, Car=479, Motorcycle=103, Truck=97`)
    - `val`: **127 ảnh** (`2 custom + 125 kaggle`) · 236 boxes (`Ambulance=32, Bus=23, Car=125, Motorcycle=26, Truck=30`)
    - `test`: **69 ảnh** (`6 custom + 63 kaggle`) · 159 boxes (`Ambulance=9, Bus=21, Car=99, Motorcycle=20, Truck=10`)
    - **Tổng:** **641 ảnh gốc duy nhất · 1,258 boxes · 0 lỗi định dạng nhãn**.
- **Riêng tư:** Toàn bộ biển số đọc được trên các ảnh bổ sung (`2.jpg`, `3.jpg`, `11.jpg`, `images.jpg`) và khuôn mặt người đi bộ (`7.jpg`) đều được **làm mờ bằng Gaussian blur** trước khi đưa vào `dataset_custom/` và `dataset/`; thư mục ảnh gốc chưa làm mờ (`data_car/`) được đưa vào `.gitignore` để không push lên repo.

## 3. Model và train
- **Bài toán & mô hình:** Object Detection 5 lớp, fine-tune từ trọng số pretrained **`yolo26n.pt`** (2.39M tham số, 5.4 GFLOPs).
- **Lý do chọn cấu hình:** Máy chạy chỉ có CPU (Intel Core i5-1135G7, không có CUDA GPU), nên chọn biến thể nano (`yolo26n`), kích thước ảnh `imgsz=256`, `batch=8`, `epochs=12`, `seed=0` để đảm bảo hội tụ ổn định, suy luận nhanh trên CPU (~34–38 ms/ảnh inference thuần) và file trọng số nhẹ (**5.41 MB**).
- **Nơi train, thời gian & log:**
  - Train cục bộ trên CPU laptop bằng lệnh `python src/train.py --epochs 12 --imgsz 256 --batch 8 --device cpu --workers 0 --seed 0`, tổng thời gian **818.9 giây (~13.6 phút)**.
  - Log từng epoch: [docs/train-log.csv](docs/train-log.csv) (`val mAP50` tăng từ `0.415` ở epoch 1 lên **`0.645`** ở epoch 12; `val mAP50-95` tăng đều lên **`0.498`**).
  - Trọng số tốt nhất theo `val`: [models/final.pt](models/final.pt) (`5.41 MB`), cấu hình lưu tại [models/train_config.txt](models/train_config.txt).
- **Chọn ngưỡng confidence trên `val`:** Chạy [src/select_threshold.py](src/select_threshold.py) quét 12 mức `conf` từ `0.15` đến `0.70` chỉ trên 127 ảnh `val` (log tại [docs/val-threshold-sweep.txt](docs/val-threshold-sweep.txt)). Chốt **`conf = 0.20`** lưu vào [models/conf.txt](models/conf.txt) vì đạt `F1` cao nhất trên `val` (`0.624`) với `Ambulance Recall = 0.844`, `Precision = 0.644` và `Recall = 0.606`.

## 4. Đo trung thực
Chạy **duy nhất 1 lượt đo cuối** trên tập `test` tách riêng bằng [src/evaluate_test.py](src/evaluate_test.py) sau khi đã khóa `models/final.pt` và ngưỡng `conf = 0.20` từ `val`.

Kết quả test: mAP50 = 0.740, mAP50-95 = 0.543, Precision = 0.723, Recall = 0.623, F1 = 0.669

- **Quy mô & tốc độ đo:** **69 ảnh test** (`63 kaggle + 6 custom`), **159 boxes**, ngưỡng khóa `conf = 0.20`, `IoU ≥ 0.5`, `imgsz = 256`. Tổng `TP = 99`, `FP = 38`, `FN = 60` (43/69 ảnh có ít nhất 1 lỗi). Tốc độ inference thuần trên CPU: **38.2 ms/ảnh** (end-to-end: **67.7 ms/ảnh**).
- **Kết quả riêng trên 6 ảnh `custom` đường phố thực tế chưa thấy (30 boxes):** `TP = 21`, `FP = 3`, `FN = 9` → **`Precision = 0.875`, `Recall = 0.700`, `F1 = 0.778`**.
- **Chi tiết theo lớp trên toàn bộ 69 ảnh test ở `conf = 0.20`** (log đầy đủ tại [docs/test-metrics.txt](docs/test-metrics.txt)):
  - `Ambulance`: GT=9, TP=8, FP=9, FN=1 → **Precision = 0.471, Recall = 0.889, F1 = 0.615** (đạt mục tiêu Recall ≥ 0.80)
  - `Bus`: GT=21, TP=18, FP=6, FN=3 → **Precision = 0.750, Recall = 0.857, F1 = 0.800**
  - `Car`: GT=99, TP=60, FP=17, FN=39 → **Precision = 0.779, Recall = 0.606, F1 = 0.682**
  - `Motorcycle`: GT=20, TP=9, FP=4, FN=11 → **Precision = 0.692, Recall = 0.450, F1 = 0.545**
  - `Truck`: GT=10, TP=4, FP=2, FN=6 → **Precision = 0.667, Recall = 0.400, F1 = 0.500**

### Phân tích 4 lỗi thật trên tập test

1. **Khác biệt miền dữ liệu (xe mô hình trong hộp giấy) & nhầm lớp `Car → Truck` (`kaggle_0028_6bc019fc59fce6bc.jpg`, TP=1, FP=1, FN=5):**
   Ảnh trong tập test là kệ hộp xe đồ chơi trưng bày (6 box `Car`). Model chỉ nhận đúng 1 xe xanh trên cùng (`Car 0.43`), nhận nhầm chiếc xe vàng nằm gọn trong khung hộp chữ nhật thành `Truck (0.23)` vì viền hộp tạo dáng vuông giống thùng xe tải, và bỏ sót 4 xe đồ chơi còn lại.
   ![Lỗi 1 - Xe đồ chơi trong hộp bị nhầm thành Truck](docs/errors/error_1.png)

2. **Bỏ sót toàn bộ xe rất nhỏ ở xa sát mép ảnh (`kaggle_0025_621edf1632f6f63c.jpg`, TP=1, FP=0, FN=3):**
   Model phát hiện chính xác đầu xe xanh ở gần góc dưới trái (`Car`), nhưng bỏ sót cả 3 chiếc ô tô đỗ nối đuôi ở lề đường phía xa bên mép phải vì khi nén về `imgsz=256`, mỗi xe chỉ còn vài pixel.
   ![Lỗi 2 - Bỏ sót xe nhỏ ở xa](docs/errors/error_2.png)

3. **Che khuất dày đặc và lệch box trên cụm xe máy (`kaggle_0015_31d30eccf56cac5f.jpg`, TP=3, FP=2, FN=5):**
   Có 8 xe máy đỗ san sát chồng lấn mạnh lên nhau. Model khớp đúng 3 xe, bỏ sót 5 xe bị che sâu ở giữa/hậu cảnh, và tạo 2 box lệch vị trí (`Motorcycle 0.39` và `0.22`) không đạt ngưỡng `IoU ≥ 0.5` với box GT.
   ![Lỗi 3 - Che khuất cụm xe máy](docs/errors/error_3.png)

4. **Nhiễu từ vùng làm mờ riêng tư & chồng lấn trên đường phố Việt Nam (`custom_0004_vn_7.jpg`, TP=5, FP=3, FN=3):**
   Trên ảnh đường phố Việt Nam tự bổ sung có 8 xe đi xen kẽ, model nhận diện tốt các xe chính diện (`Car 0.84`, `Motorcycle 0.40`), nhưng ở ngưỡng thấp `conf=0.20` đã **báo nhầm vùng làm mờ khuôn mặt người đi bộ bên lề phải thành `Car 0.31`** (do khối chữ nhật mờ tạo cạnh giống thân xe), đồng thời hơi lệch box ở cụm taxi xanh phía sau (`Car 0.24`) và xe máy đi sát nhau (`Motorcycle 0.25`).
   ![Lỗi 4 - Báo nhầm vùng làm mờ trên ảnh đường phố Việt Nam](docs/errors/error_4.png)

- **Giới hạn của phép đo:** Tập test gồm 69 ảnh (trong đó `Ambulance` chỉ có 9 vật, `Truck` 10 vật và phần ảnh tự bổ sung có 6 ảnh test). Do đó các chỉ số theo từng lớp hiếm có phương sai cao; ngoài ra ảnh tự bổ sung hiện chưa có thêm mẫu `Ambulance` ở Việt Nam.

## 5. App
Ứng dụng **Traffic Monitor & Emergency Vehicle Alert** ([src/app.py](src/app.py) và [src/traffic_logic.py](src/traffic_logic.py)) chuyển hóa đầu ra bounding box của model thành quyết định điều phối giao thông qua 3 lớp:
1. **Model (`models/final.pt` + `models/conf.txt`):** Nhận diện 5 loại phương tiện ở ngưỡng đã chốt trên `val` (`0.20`).
2. **Luật quyết định & chống nhấp nháy ([src/traffic_logic.py](src/traffic_logic.py)):**
   - Đếm số xe theo từng lớp và quy đổi **tải giao thông PCU** (`Motorcycle=0.5`, `Car=1.0`, `Ambulance=1.5`, `Bus=2.5`, `Truck=2.5`) để xếp mức: **Thông thoáng** (`PCU < 4.0`), **Đông đúc** (`4.0 ≤ PCU < 8.0`), **Ùn tắc** (`PCU ≥ 8.0`).
   - Kích hoạt **cảnh báo ưu tiên xe cứu thương** và **cảnh báo ùn tắc** kèm khuyến nghị hành động rõ ràng.
   - Trên chế độ video (`--video`), dùng tracking ID (`model.track`) để đếm xe duy nhất kết hợp **bộ lọc hysteresis N/M frame** (`Ambulance`: bật sau 2 frame liền, tắt sau 4 frame vắng; `Ùn tắc`: bật sau 3 frame liền, tắt sau 5 frame) và trung vị trượt 7 frame để chống cảnh báo nhấp nháy.
3. **Giao diện ([src/app.py](src/app.py)):** Hỗ trợ cả **Web Dashboard cục bộ** (`http://127.0.0.1:8000` — tải ảnh lên xem ảnh gắn nhãn, bảng đếm, tải PCU, tốc độ xử lý và khuyến nghị, không cần cài thêm framework web ngoài thư viện chuẩn) lẫn **CLI** cho ảnh đơn và video. Logic quyết định và chống nhấp nháy được kiểm thử tự động trong [tests/test_traffic_logic.py](tests/test_traffic_logic.py).

- Demo: [docs/demo.gif](docs/demo.gif) *(5 slide: giới thiệu bài toán → ca đúng phát hiện xe cứu thương → ca đông xe tính PCU → ca khó nhiều phương tiện → ca sai thật trên tập test)*
- Demo: [docs/demo/sample_result.jpg](docs/demo/sample_result.jpg) *(chạy trực tiếp trên ảnh đường phố Việt Nam `custom_0001_vn_11.jpg`)*

![Demo Traffic Monitor & Emergency Vehicle Alert](docs/demo.gif)

## 6. Thử nghiệm thêm (tuỳ chọn)
So sánh 2 lượt chạy cùng cấu hình (`yolo26n`, `12 epochs`, `imgsz=256`, `batch=8`, `seed=0`, CPU):

| Phiên bản | Dữ liệu train / val / test | Val `mAP50` | Val `mAP50-95` | Ngưỡng chốt trên `val` | Test `mAP50` | Test `mAP50-95` |
|---|---|---:|---:|---:|---:|---:|
| `base_kaggle` | 439 / 125 / 63 (Kaggle đã lọc trùng) | `0.658` | `0.481` | `0.30` | `0.722` | `0.542` |
| `merged_custom` *(final)* | 445 / 127 / 69 (+14 ảnh đường phố tự rà nhãn) | `0.644` | **`0.498`** | `0.20` | **`0.740`** | **`0.543`** |

- **Nhận xét:** Bổ sung 14 ảnh giao thông thực tế giúp cải thiện độ chính xác định vị hộp (`val mAP50-95` tăng từ `0.481` → `0.498`), nâng `test mAP50` tổng từ `0.722` → `0.740`, và trên 6 ảnh `custom` đường phố chưa thấy đạt `F1 = 0.778` (`Precision = 0.875`, `Recall = 0.700`). Tuy nhiên ở ngưỡng thấp `conf = 0.20`, số `FP` của `Ambulance` tăng (9 FP trên test) nên nếu triển khai thực tế trên ảnh tĩnh có thể cân nhắc tăng nhẹ ngưỡng lên `0.30` (val `F1 = 0.621`, `Precision` tăng từ `0.644` → `0.734`) hoặc giữ `0.20` kèm bộ lọc `N=2` frame trên video để khử nhiễu đơn frame.

## 7. Hạn chế và bước tiếp
- **App sẽ hỏng ở đâu ngoài đời:**
  - **Vật thể nhỏ/ở xa:** Do train ở `imgsz=256` để chạy nhanh trên CPU, các ô tô hoặc xe máy nhỏ ở camera góc rộng/trên cao dễ bị bỏ sót (`Motorcycle Recall = 0.450`, `Truck Recall = 0.400`).
  - **Báo nhầm ở ngưỡng thấp (`conf = 0.20`):** `Ambulance Precision` trên test mới đạt `0.471` (9 FP) và vùng hình chữ nhật làm mờ đôi khi bị nhận nhầm thành `Car` (Lỗi 4).
  - **Thiếu dữ liệu thời tiết xấu & xe cứu thương Việt Nam:** Mới có 1 ảnh ban đêm và chưa có ảnh trời mưa hoặc xe cứu thương thực tế tại Việt Nam.
- **Nếu có thêm một tuần, sẽ làm gì:**
  1. Tự quay/chụp thêm 150–200 ảnh giao thông thực tế ở Việt Nam (ngày, chiều tối, trời mưa, có xe cứu thương và xe tải) tại 3–4 tuyến đường riêng biệt, đặt vào `dataset_custom/` và giữ riêng 1 tuyến làm tập test thực địa.
  2. Train trên GPU (Colab T4) ở `imgsz=640`, `epochs=50` để giảm mạnh lỗi bỏ sót xe nhỏ ở xa, đồng thời dùng ngưỡng riêng cho lớp `Ambulance` và thử áp dụng bộ lọc làm mờ bo tròn thay vì khối chữ nhật cứng.
  3. Bổ sung vẽ vùng ROI (làn đường ưu tiên / vạch đếm) ngay trên Web UI để chỉ cảnh báo phương tiện trong đúng phạm vi cần giám sát.

## 8. Cách chạy lại
Tất cả lệnh chạy từ thư mục gốc repo. Trên Windows, khuyến nghị tạo môi trường ảo ở đường dẫn ngắn ngoài repo để tránh lỗi giới hạn độ dài đường dẫn của PyTorch.

### 1. Cài đặt môi trường
```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install --upgrade pip
& $LabPython -m pip install -r requirements.txt
```

### 2. Dữ liệu, trọng số và cấu hình ngưỡng
- Dữ liệu sạch sẵn có trong repo tại `dataset/` với file cấu hình `dataset/data.yaml` (gộp từ bản nền Kaggle `abdallahwagih/cars-detection` đã lọc trùng và 14 ảnh đã rà nhãn/làm mờ tại `dataset_custom/`).
- Trọng số đã fine-tune: `models/final.pt` (5.41 MB).
- Ngưỡng confidence đã chốt trên `val`: `models/conf.txt` (`0.20`).

### 3. Chuẩn hóa dữ liệu, train, chọn ngưỡng và đo test
```powershell
# (Tuỳ chọn) Tạo lại dataset/ sạch từ dataset_kaggle/ + dataset_custom/
& $LabPython src\prepare_dataset.py

# Fine-tune yolo26n trên CPU (tự lưu docs/train-log.csv và models/final.pt)
& $LabPython src\train.py --epochs 12 --imgsz 256 --batch 8 --device cpu --workers 0 --seed 0

# Quét và chốt ngưỡng trên val (tự lưu models/conf.txt và docs/val-threshold-sweep.txt)
& $LabPython src\select_threshold.py

# Đo 1 lượt trên tập test tách riêng (tự lưu docs/test-metrics.txt và docs/errors/)
& $LabPython src\evaluate_test.py
```

### 4. Chạy ứng dụng & kiểm thử
```powershell
# Mở giao diện Web App tại http://127.0.0.1:8000
& $LabPython src\app.py

# Chạy CLI với 1 ảnh hoặc 1 video
& $LabPython src\app.py --image dataset\images\test\custom_0001_vn_11.jpg --out docs\demo\sample_result.jpg
& $LabPython src\app.py --video path\to\traffic.mp4 --out docs\demo\traffic_out.mp4

# Tạo lại docs/demo.gif
& $LabPython src\app.py --make-demo

# Chạy unit tests & kiểm tra định dạng bài nộp
& $LabPython -m unittest discover -s tests -v
python verify.py
```
