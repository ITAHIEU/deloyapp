# DACN

## Giới thiệu
Đây là dự án Đồ án tốt nghiệp K22 (DACN-K22) của sinh viên trường Đại học Bách Khoa TP.HCM.

## Các kỹ thuật và công nghệ sử dụng
- **Giao diện người dùng:** Sử dụng Streamlit để xây dựng giao diện web trực quan, cho phép người dùng chọn điểm xuất phát, điểm đến trên bản đồ và xem kết quả tìm đường.
- **Xử lý bản đồ và hiển thị:** Sử dụng Folium để hiển thị bản đồ, đánh dấu các điểm và vẽ đường đi; tích hợp bản đồ vào Streamlit qua streamlit_folium.
- **Xử lý dữ liệu và tiền xử lý:** Đọc dữ liệu từ file CSV, JSON, scaler với Pandas, JSON, Joblib; chuẩn hóa, sắp xếp, kiểm tra dữ liệu đầu vào; tái tạo đặc trưng (features) cho các cạnh của đồ thị.
- **Xây dựng đồ thị:** Sử dụng NetworkX để xây dựng đồ thị có hướng (Directed Graph) từ dữ liệu giao thông.
- **Mô hình học sâu:** Xây dựng mô hình Q-Network (Deep Q-Learning) bằng PyTorch để dự đoán Q-value cho bài toán tìm đường; sử dụng Embedding cho các node, kết hợp đặc trưng cạnh và các node liên quan.
- **Thuật toán tìm đường:**
  - Dijkstra: Tìm đường ngắn nhất truyền thống dựa trên trọng số (thời gian di chuyển).
  - AI Hybrid Best-First Search: Kết hợp nhiều tiêu chí (top-Q, top-heuristic, top-lowcost, random), sử dụng heuristic dựa trên khoảng cách Haversine và tốc độ giả định, prune các nhánh không hiệu quả, fallback sang Dijkstra nếu AI không tìm được đường.
- **So sánh hiệu suất:** So sánh kết quả giữa AI và Dijkstra về thời gian, số node, và hiệu suất.

## Cấu trúc thư mục
- `run.py`: File chạy chính của dự án.
- `requirements.txt`: Danh sách các thư viện Python cần cài đặt.
- `data/`: Thư mục chứa dữ liệu đầu vào, bao gồm:
  - `final_training_data.csv`
  - `node_mapping.json`
  - `scaler.pkl`
- `checkpoints/`: Thư mục lưu các checkpoint của mô hình:
  - `model_best_val.pt`
  - `model_latest.pt`

## Hướng dẫn cài đặt
1. Tạo môi trường ảo (nếu cần):
   ```bash
   python -m venv venv
   ```
2. Kích hoạt môi trường ảo:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```
3. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -r requirements.txt
   ```

## Hướng dẫn chạy
```bash
python run.py
```

## Đóng góp
Mọi đóng góp, ý kiến hoặc báo lỗi vui lòng tạo issue hoặc pull request trên repository này.

## Thông tin liên hệ
- Email: hiep.ngo2211047k22@hcmut.edu.vn
- GitHub: [MinhHiepne](https://github.com/MinhHiepne)
# deloyapp
