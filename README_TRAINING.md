# YOLO Training Manager - Hướng dẫn sử dụng

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy ứng dụng

```bash
python train_gui.py
```

## Hướng dẫn sử dụng

### 1. Chọn Dataset
- Click nút **Browse** để chọn file `data.yaml` từ dataset đã export
- File `data.yaml` phải chứa thông tin về đường dẫn train/val và danh sách classes

### 2. Cấu hình Training

#### Task Type (Quan trọng!)
- **Detect**: Dùng cho dataset có annotation dạng Bounding Box
  - Sẽ load model: `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`
- **Segment**: Dùng cho dataset có annotation dạng Polygon/Mask
  - Sẽ load model: `yolov8n-seg.pt`, `yolov8s-seg.pt`, `yolov8m-seg.pt`

#### Model Size
- **n (Nano)**: Nhẹ nhất, train nhanh, độ chính xác thấp nhất
- **s (Small)**: Cân bằng
- **m (Medium)**: Nặng hơn, train lâu hơn, độ chính xác cao hơn

#### Các tham số khác
- **Epochs**: Số vòng lặp training (mặc định 50)
- **Image Size**: Kích thước ảnh input (mặc định 640)
- **Use GPU**: Tick vào nếu máy có GPU NVIDIA với CUDA

### 3. Bắt đầu Training
- Click **Start Training**
- Quá trình training sẽ hiển thị log real-time trong khung màu đen
- Sau khi hoàn thành, tool sẽ:
  1. Train model
  2. Tự động export ra file `.onnx`
  3. Mở thư mục chứa kết quả

### 4. Kết quả

File kết quả sẽ được lưu trong thư mục:
```
runs/train/exp/
├── weights/
│   ├── best.pt          # Model tốt nhất
│   ├── last.pt          # Model epoch cuối
│   └── best.onnx        # File ONNX để dùng cho C#
├── results.png          # Biểu đồ metrics
├── confusion_matrix.png # Ma trận confusion
└── ...
```

### 5. Sử dụng file ONNX trong C#

File `best.onnx` có thể được dùng với:
- ML.NET
- ONNX Runtime
- Hoặc các thư viện inference khác trong C#

## Lưu ý

- Đảm bảo file `data.yaml` có cấu trúc đúng format của YOLO
- Nếu training bị lỗi CUDA, tắt checkbox "Use GPU"
- Với dataset lớn, nên chọn epochs cao hơn (100-200)
- Model size càng lớn thì kết quả càng tốt nhưng inference sẽ chậm hơn
