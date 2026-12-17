# DS102 - Học máy thống kê (Statistical Machine Learning)


## 👤 Thông tin sinh viên

- **Họ và tên:** Lê Phạm Gia Huy
- **Mã số sinh viên:** 24520668
- **Lớp:** DS102.R11.CNVN
- **Học phần:** DS102 - Học máy thống kê
- **Giảng viên hướng dẫn:** ThS. Nguyễn Hiếu Nghĩa

---

## 📁 Cấu trúc thư mục

```text
DS102.R11.CNVN.2_24520668_LePhamGiaHuy/
│
├── README.md                                    # File tài liệu mô tả tổng quan
│
├── 24520668_LePhamGiaHuy_BTTH1/                 # Bài thực hành 01: Tối ưu hóa & Thu thập dữ liệu
│   ├── 24520668_LePhamGiaHuy_LAB01_Bai01.py     # Bài 1: Tối ưu hàm đa biến bằng phương pháp Newton
│   ├── 24520668_LePhamGiaHuy_LAB01_Bai02.py     # Bài 2: Web scraping dữ liệu các đội hockey
│   ├── hockey_teams.csv                         # Dữ liệu thu thập dạng CSV
│   ├── hockey_teams.tsv                         # Dữ liệu thu thập dạng TSV
│   └── hockey_teams.json                        # Dữ liệu thu thập dạng JSON
│
├── 24520668_LePhamGiaHuy_BTTH2/                 # Bài thực hành 02: Hồi quy Logistic & Softmax
│   ├── preliminaries.ipynb                      # Cơ sở toán học, xác suất và đạo hàm Cross-Entropy
│   ├── assignments.ipynb                        # Đề bài yêu cầu của bài thực hành 02
│   │
│   ├── using-MNIST-dataset/                     # Thực nghiệm trên tập dữ liệu nhận dạng chữ số viết tay MNIST
│   │   ├── assignment-1.py                      # Bài 1: Logistic Regression thuần NumPy (phân loại nhị phân 0 & 1)
│   │   ├── assignment-2.py                      # Bài 2: Softmax Regression thuần NumPy (phân loại đa lớp 0-9)
│   │   └── assignment-3.py                      # Bài 3: Hồi quy Logistic & Softmax với Scikit-learn
│   │
│   └── using-crawled-data/                      # Ứng dụng thực tế trên tập dữ liệu Hockey cào từ BTTH 1
│       ├── assignment-1.py                      # Bài 1: Dự đoán tỉ lệ thắng mùa kế tiếp (> 50%) qua Logistic Regression
│       ├── assignment-2.py                      # Bài 2: Phân loại 3 mức thành tích mùa kế tiếp qua Softmax Regression
│       └── assignment-3.py                      # Bài 3: Hồi quy Logistic & Softmax với Scikit-learn
│
├── 24520668_LePhamGiaHuy_BTTH3/                 # Bài thực hành 03: Hồi quy tuyến tính (Linear Regression)
│   ├── preliminaries.ipynb                      # Cơ sở lý thuyết: OLS, tính chất BLUE, overfitting & regularization, ML/MAP
│   ├── assignments.ipynb                        # Đề bài và bài làm của bài thực hành 03 (Bài 1 - 4)
│   │
│   └── forest+fires/                            # Tập dữ liệu Forest Fires (UCI)
│       ├── forestfires.csv                      # Dữ liệu 517 vụ cháy rừng, biến mục tiêu là diện tích cháy (area)
│       └── forestfires.names                    # Mô tả các thuộc tính của tập dữ liệu
│
├── 24520668_LePhamGiaHuy_BTTH4/                 # Bài thực hành 04: Support Vector Machine (SVM)
│   ├── preliminaries.ipynb                      # Cơ sở lý thuyết: kernel, SVM, dạng đối ngẫu, soft margin, hinge loss
│   ├── lagrange-KTT-multiplier.ipynb            # Nhân tử Lagrange và điều kiện KKT
│   ├── SMO.ipynb                                # Thuật toán SMO cho hard-margin và soft-margin SVM
│   └── assignments.ipynb                        # Đề bài và bài làm của bài thực hành 04
│
└── 24520668_LePhamGiaHuy_BTTH5/                 # Bài thực hành 05: Phân cụm (K-Means & Gaussian Mixture Model)
    ├── preliminaries.ipynb                      # Cơ sở lý thuyết: K-means, hàm mục tiêu J, thuật toán EM, Gaussian Mixture
    └── assignments.ipynb                        # Đề bài và bài làm của bài thực hành 05
                                                 #   - K-Means (NumPy): 3 bài, kèm nhận xét về khởi tạo tâm, kích thước cụm, hiệp phương sai
                                                 #   - GMM (NumPy, huấn luyện bằng EM): phân cụm dữ liệu giả và lọc nền ảnh
```

