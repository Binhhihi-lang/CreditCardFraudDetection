# CẨM NANG HIỂU NHANH ĐỒ ÁN HỌC MÁY & KỊCH BẢN BÁO CÁO TIẾN ĐỘ 01
## ĐỀ TÀI 6: PHÁT HIỆN GIAO DỊCH GIAN LẬN THẺ TÍN DỤNG (CREDIT CARD FRAUD DETECTION)
**Nhóm thực hiện:** Nhóm 4 - Lớp 68PM2 - Khoa CNTT - Trường Đại học Xây dựng Hà Nội (HUCE)

---

# PHẦN I: GIẢI THÍCH ĐỒ ÁN TỪ CON SỐ 0 (TỪ NGHIỆP VỤ ĐẾN TRIỂN KHAI)

## Trạm 1: Bài toán thực tế & Dữ liệu chúng ta có là gì? (Nghiệp vụ)

### 1. Câu chuyện đời thường
Hãy tưởng tượng chúng ta là **Ngân hàng**. Mỗi giây có hàng nghìn người quẹt thẻ tín dụng để mua hàng. Trong đó có kẻ gian ăn cắp thông tin thẻ của khách để quẹt trộm.
* **Nhiệm vụ của Hệ thống Học máy (AI):** Ngay khoảnh khắc thẻ vừa quẹt, máy tính phải nhìn vào thông tin giao dịch đó và phán đoán trong tích tắc:
  * **`0` (Giao dịch Bình thường):** Cho phép thanh toán.
  * **`1` (Giao dịch Gian lận):** Chặn ngay lập tức hoặc gửi cảnh báo xác minh.
* Trong Học máy, bài toán chỉ đoán 1 trong 2 nhãn (`0` hoặc `1`) gọi là **Bài toán Phân loại nhị phân (Binary Classification)**.

### 2. Bảng dữ liệu `creditcard.csv` có gì?
Bộ dữ liệu gốc trên Kaggle gồm **284,807 dòng** (tương ứng 284,807 lần quẹt thẻ thật ở Châu Âu trong 2 ngày) và **31 cột**:
* **Cột `Time`:** Thời điểm quẹt thẻ (tính bằng số giây trôi qua kể từ giao dịch đầu tiên trong bảng, từ `0` đến `172,792` giây).
* **Cột `Amount`:** Số tiền quẹt thẻ (ví dụ: `0 USD`, `5.99 USD`, `25,691 USD`...).
* **28 cột bí ẩn `V1, V2, ..., V28`:**
  * *Tại sao không phải là "Tên chủ thẻ", "Tên cửa hàng", "Vị trí GPS"?* Vì lý do **bảo mật thông tin khách hàng**, ngân hàng không được phép công khai thông tin gốc. Họ đã dùng thuật toán nén và biến đổi dữ liệu tên là **PCA (Principal Component Analysis - Phân tích thành phần chính)** để mã hóa các thông tin nhạy cảm của khách thành 28 con số thực `V1..V28`.
  * Dù người thường nhìn vào không biết `V14` là thông tin gì, nhưng quy luật toán học của hành vi gian lận vẫn nằm nguyên trong các con số này!
* **Cột `Class` (Nhãn mục tiêu):** Đáp án để dạy cho máy học (`0`: Bình thường, `1`: Gian lận).

---

## Trạm 2: Cái bẫy lớn nhất của bài toán — "Mò kim đáy bể" (Imbalanced Data)

Trong 284,807 lần quẹt thẻ ban đầu, chỉ có **492 lần là gian lận** (sau khi xóa các dòng bị trùng lặp thì còn **473 lần gian lận trên 283,726 giao dịch**, tức là chỉ chiếm **0.1667% ~ 0.17%** — cứ khoảng 600 giao dịch mới có 1 kẻ gian!).

### Tại sao dữ liệu mất cân bằng lại tạo ra "cái bẫy"?
* Giả sử ta tạo ra một mô hình "lười biếng" (trong code nhóm gọi là **`DummyClassifier` - Baseline ngây thơ**): Bất kỳ giao dịch nào đưa vào, nó cũng nhắm mắt phán: *"Bình thường hết! Không có ai gian lận cả!"*.
* Nếu chấm điểm bằng **Độ chính xác tổng thể (`Accuracy`)**: Vì 99.83% giao dịch ngoài đời là bình thường, nên mô hình "vô dụng" này đoán đúng tới **99.83%**! Nhưng thực tế nó **bỏ lọt 100% tội phạm**!

### Quy tắc sống còn của đề tài (Điểm mấu chốt khi thuyết trình)
Trong bài toán dữ liệu mất cân bằng cực đoan (0.17%), **tuyệt đối không dùng `Accuracy` để đánh giá mô hình**. Thay vào đó, nhóm sử dụng bộ chỉ số chuyên dụng:
1. **`Recall` (Độ nhạy / Tỷ lệ bắt trúng tội phạm):** Trong 100 vụ gian lận thực sự, mô hình bắt được bao nhiêu vụ?
   $$\text{Recall} = \frac{TP}{TP + FN}$$
   *(Quan trọng số 1 với ngân hàng vì bỏ lọt 1 vụ gian lận `FN` là mất trắng hàng nghìn USD).*
2. **`Precision` (Độ chuẩn xác khi báo động):** Trong 100 lần mô hình hú còi báo động gian lận, có bao nhiêu lần là gian lận thật (`TP`), bao nhiêu lần là báo nhầm làm phiền khách hàng (`FP`)?
   $$\text{Precision} = \frac{TP}{TP + FP}$$
3. **`F2-Score`:** Trung bình điều hòa có trọng số giữa Precision và Recall, trong đó **coi trọng việc bắt gian lận (`Recall`) gấp đôi việc tránh báo nhầm (`Precision`)**.
4. **`PR-AUC` (Precision-Recall Area Under Curve - Chỉ số chính):** Diện tích dưới đường cong Precision-Recall. Khác với `ROC-AUC` (vốn bị làm đẹp giả tạo do số lượng giao dịch bình thường `TN` quá lớn), `PR-AUC` chỉ tập trung vào lớp thiểu số (gian lận), phản ánh khắt khe và trung thực nhất năng lực của mô hình.

---

## Trạm 3: Làm sạch, Chống "Lộ đề thi" (Anti-Data Leakage) & Khám phá dữ liệu (EDA)

Trước khi dạy máy học, trong `01_EDA_Preprocessing.ipynb` và `fraud_pipeline.py`, nhóm thực hiện 2 bước nền tảng:

### 1. Làm sạch dòng trùng lặp (`clean_data`) & Chia tập dữ liệu (`split_data`)
* **Thế nào là dòng trùng lặp (`df.duplicated()`)?**
  * Không phải là "cùng 1 chủ thẻ quẹt 2 lần ở 2 thời điểm khác nhau", mà là **trùng khít 100% cả 31 cột** (từ số giây `Time`, số tiền `Amount`, nhãn `Class` đến cả 28 số thập phân `V1..V28`).
  * *Nguyên nhân thực tế:* Lỗi ghi đúp log của hệ thống ngân hàng (double-logging / retry khi mạng lag) hoặc bấm đúp thanh toán trong cùng 1 tích tắc.
  * *Số liệu của nhóm:* Phát hiện và loại bỏ **1,081 dòng trùng lặp** (trong đó có **19 dòng gian lận trùng**). Dữ liệu sạch còn **283,726 dòng** (**473 ca gian lận**, tỷ lệ **0.1667%**).
* **Tại sao phải xóa dòng trùng và chia Train/Test (80/20) NGAY TỪ ĐẦU?**
  * Nếu không xóa dòng trùng trước khi chia, 1 bản sao sẽ rơi vào tập **Train** (sách ôn tập) và bản sao y hệt kia rơi vào tập **Test** (đề thi cuối kỳ) $\rightarrow$ Mô hình "thuộc lòng đề thi" (**Rò rỉ dữ liệu - Data Leakage**), làm điểm số bị ảo.
  * Nhóm chia theo phương pháp **Stratified Split (Phân tầng)** để giữ nguyên tỷ lệ 0.167% gian lận ở cả 2 tập:
    * **Tập `Train` (80%):** **226,980 giao dịch** (chứa **378 ca gian lận**) $\rightarrow$ Dùng để vẽ biểu đồ EDA và huấn luyện mô hình.
    * **Tập `Test` (20%):** **56,746 giao dịch** (chứa **95 ca gian lận**) $\rightarrow$ "Đóng băng" hoàn toàn, chỉ mở ra đúng 1 lần ở bước đánh giá cuối cùng.

### 2. Khám phá dữ liệu (EDA) trên tập Train — 3 Phát hiện nghiệp vụ
Khi vẽ các biểu đồ từ `01` đến `09` trên tập Train, nhóm tìm ra 3 quy luật hành vi của tội phạm:
1. **Quy luật Số tiền (`Amount`):** Phân phối số tiền bị lệch phải cực nặng (nhiều giao dịch ngoại lai rất lớn). Đặc biệt, tội phạm rất hay thực hiện các giao dịch **nhỏ hơn 1 USD (`Amount < 1`)** để "dò thẻ / quẹt thử" (*Card Testing*) xem thẻ còn hoạt động không trước khi rút tiền lớn.
2. **Quy luật Thời gian (`Time`):** Khi quy đổi số giây sang khung giờ 24h trong ngày, tỷ lệ gian lận tăng vọt vào **ban đêm và rạng sáng (0h - 6h sáng)** khi chủ thẻ đang ngủ say không để ý tin nhắn thông báo.
3. **Quy luật trên 28 biến PCA (`V1..V28`):** Bằng kiểm định thống kê **Kolmogorov-Smirnov (KS-statistic)** và hệ số tương quan, nhóm xác định được 4 biến phân tách rõ rệt nhất giữa người thường và kẻ gian là **`V14`, `V12`, `V10`, `V17`** (cùng với `V4`, `V11`). Các điểm ngoại lai (outliers) trên những biến này chính là nơi tập trung giao dịch gian lận $\rightarrow$ **Tuyệt đối không được xóa Outliers!**

---

## Trạm 4: Tiền xử lý & Kỹ nghệ Đặc trưng trong Pipeline (`fraud_pipeline.py`)

Từ các phát hiện EDA ở Trạm 3, nhóm thiết kế một dây chuyền khép kín sử dụng `imblearn.pipeline.Pipeline`:

```mermaid
flowchart LR
    A["Dữ liệu thô (30 cột)<br/>Time, V1..V28, Amount"] --> B["Bước 1: FraudFeatureEngineer<br/>(Tạo đặc trưng mới -> 41 cột)"]
    B --> C["Bước 2: ColumnTransformer<br/>(Impute + Scale + OneHot -> 43 cột)"]
    C --> D["Bước 3: Sampler (Chỉ chạy khi Fit)<br/>(class_weight / SMOTE / Undersampling)"]
    D --> E["Bước 4: Mô hình Học máy<br/>(Baseline / ML Models)"]
```

### Công đoạn 1: Tạo đặc trưng mới không trạng thái (`FraudFeatureEngineer`)
* **Tại sao gọi là "Không trạng thái" (Stateless)?** Vì hàm `fit()` của nó không học bất kỳ giá trị trung bình hay phương sai nào từ toàn tập dữ liệu; mỗi dòng được tính toán độc lập từ chính dòng đó $\rightarrow$ Chống rò rỉ dữ liệu tuyệt đối.
* **Các cột mới được tạo ra:**
  * `Amount_log = log1p(Amount)`: Nén độ lệch phải của số tiền.
  * `Amount_small = (Amount < 1)`: Cờ nhị phân (0/1) bắt hành vi quẹt thử thẻ (*Card Testing*).
  * `Hour = (Time % 86400) / 3600`: Giờ trong ngày (0h – 24h), đồng thời **bỏ cột `Time` gốc** vì số giây tuyệt đối không có ý nghĩa khi áp dụng cho các ngày tương lai.
  * `Hour_sin`, `Hour_cos`: Mã hóa vòng tròn lượng giác để máy tính hiểu `23h59` đêm nằm sát `0h00` sáng.
  * `Period`: Chia thành 4 buổi (`night`, `morning`, `afternoon`, `evening`).
  * `V_norm`: Độ dài vector (chuẩn Euclidean $L_2$) của `V1..V28` ($\sqrt{\sum V_i^2}$), đo mức độ bất thường tổng thể của giao dịch.
  * `V14_x_V12`, `V14_x_V10`, `V14_x_V17`, `V12_x_V10`: Nhân tương tác giữa các biến PCA mạnh nhất để khuếch đại tín hiệu gian lận.

### Công đoạn 2: Chuẩn hóa theo từng nhóm cột (`ColumnTransformer`)
* **Nhóm V và biến tương tác (33 cột):** Điền khuyết `SimpleImputer(median)` + **`StandardScaler`** (đưa về trung bình 0, phương sai 1).
* **Nhóm Số tiền & Thời gian (`Amount`, `Amount_log`, `Hour`, `Hour_sin`, `Hour_cos`):** Điền khuyết `SimpleImputer(median)` + **`RobustScaler`** (co giãn bằng Trung vị `Median` và Khoảng tứ phân vị `IQR`, giúp không bị các giao dịch ngoại lai hàng chục ngàn USD làm méo thang đo).
* **Cờ nhị phân (`Amount_small`):** Giữ nguyên.
* **Biến phân loại (`Period`):** Mã hóa **`OneHotEncoder`** thành 4 cột nhị phân $\rightarrow$ Đầu ra sau bước này có tổng cộng **43 cột đặc trưng**.

### Công đoạn 3: 3 Chiến lược xử lý mất cân bằng dữ liệu
1. **`class_weight` (Trọng số lớp):** Không thêm/bớt dữ liệu, nhưng phạt nặng trong hàm mất mát nếu mô hình bỏ sót lớp gian lận.
2. **`SMOTE` (Oversampling):** Sinh thêm các mẫu gian lận nhân tạo bằng cách nội suy tuyến tính giữa các điểm gian lận lân cận (tăng tỷ lệ gian lận/bình thường lên `0.1`, tức 1 gian lận : 10 bình thường).
3. **`RandomUnderSampler` (Undersampling):** Cắt bớt ngẫu nhiên các giao dịch bình thường để giảm chênh lệch (giúp tốc độ chạy cực nhanh, phù hợp cho thuật toán nặng như `k-NN`).

---

## Trạm 5: Huấn luyện 5 Họ Mô hình & Chọn Nhà Vô Địch (`02_Modeling_Evaluation.ipynb`)

Nhóm đánh giá các mô hình bằng quy trình **5-Fold Stratified Cross-Validation** trên tập Train (chia tập Train làm 5 phần đều nhau, luân phiên 4 phần học - 1 phần thi thử):

1. **Mô hình Baseline (Cơ sở):**
   * `DummyClassifier (prior)`: Luôn đoán theo tỷ lệ lớp $\rightarrow$ `Accuracy = 99.83%` nhưng `PR-AUC = 0.0017`, `Recall = 0%`.
   * `Logistic Regression (Mặc định)`: Mô hình học máy tuyến tính cơ sở đầu tiên $\rightarrow$ Đạt `PR-AUC (CV) = 0.8197 ± 0.0335`, `Recall = 71.69%`, `Precision = 89.61%`.
2. **Thử nghiệm 5 họ thuật toán & Tinh chỉnh siêu tham số (`GridSearchCV` / `RandomizedSearchCV`):**
   * **Họ Tuyến tính:** `Logistic Regression`
   * **Họ Láng giềng:** `k-NN` (chỉ đi với `Undersampling` vì độ phức tạp $\mathcal{O}(N \times d)$ quá lớn)
   * **Họ Cây đơn lẻ:** `Decision Tree` (kiểm soát Overfitting bằng cắt tỉa `max_depth`, `min_samples_leaf`)
   * **Họ Tập hợp song song (Bagging):** `Random Forest` (trồng nhiều cây độc lập rồi bỏ phiếu)
   * **Họ Tập hợp tuần tự (Boosting):** `XGBoost` (trồng các cây nối tiếp nhau, cây sau sửa sai cho cây trước)
3. **Tối ưu ngưỡng quyết định (`Threshold Tuning`) & Mở khóa Tập Test:**
   * Thay vì dùng ngưỡng mặc định `0.5`, nhóm tìm ngưỡng tối ưu hóa chỉ số **F2-Score** trên dự đoán Out-of-fold của tập Train (với XGBoost là **$p^* \approx 0.4671$**).
   * **Kết quả cuối cùng trên Tập Test độc lập (56,746 giao dịch - 95 ca gian lận):**
     * **XGBoost (Vô địch):** `PR-AUC = 0.8197`, bắt trúng **73/95 ca gian lận (`Recall = 76.8%`)**, chỉ báo nhầm đúng **3 ca** trên 56,651 giao dịch bình thường (**`Precision = 96.1%`**), `F2-Score = 0.800`, `MCC = 0.859`.
4. **Giải thích mô hình bằng SHAP (XAI) & Phân tích lỗi (Error Analysis):**
   * Mổ xẻ 22 ca gian lận bị bỏ lọt (`False Negatives`) và 3 ca báo nhầm (`False Positives`).
   * Dùng biểu đồ **SHAP Summary Plot** để chứng minh các đặc trưng `V4`, `V14`, `V12` và biến tương tác mới `V14_x_V10` đóng góp lớn nhất vào quyết định của mô hình.

---

## Trạm 6: Đóng gói & Triển khai Sản phẩm (`predict.py` & `app.py`)

* Toàn bộ Pipeline đã huấn luyện kèm ngưỡng tối ưu `0.4671` được đóng gói vào file `models/best_model.joblib`.
* Cung cấp công cụ dòng lệnh `predict.py` và **Webapp tương tác trực quan bằng Streamlit (`app.py`)** + **Docker (`Dockerfile`, `docker-compose.yml`)** cho phép tải file giao dịch lên hoặc nhập giao dịch trực tiếp để kiểm tra gian lận theo thời gian thực.

---
---

# PHẦN II: KỊCH BẢN THUYẾT TRÌNH BÁO CÁO TIẾN ĐỘ 01 (MILESTONE 1)

> [!IMPORTANT]
> **Phạm vi Báo cáo tiến độ 01:**
> * Yêu cầu của giảng viên ở buổi này là kiểm tra: **(1) Sơ đồ EDA**, **(2) Chiến lược tiền xử lý**, và **(3) Mã nguồn Notebook chứa mô hình Baseline đầu tiên**.
> * **Mẹo trình bày:** Đóng vai nhóm đang ở đúng cột mốc Tiến độ 1 (đã hoàn thành xuất sắc EDA, xây dựng xong Pipeline chống rò rỉ dữ liệu và chạy xong Baseline + khảo sát chiến lược mất cân bằng làm bàn đạp cho giai đoạn 2).

## 1. Chuẩn bị trước khi lên bảng (Checklist 2 phút)
Mở sẵn 3 cửa sổ trên máy tính:
1. **Tab 1:** Notebook `03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb` (đã chạy sẵn toàn bộ output và biểu đồ).
2. **Tab 2:** File code `03_SourceCode/fraud_pipeline.py` (để show cấu trúc class `FraudFeatureEngineer` và hàm `build_preprocessor`, `build_pipeline`).
3. **Tab 3:** Notebook `03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb` (kéo tới **Mục 1, 2, 3**: Thiết lập CV, Mô hình Baseline và So sánh chiến lược mất cân bằng).

---

## 2. Lời thoại thuyết trình chi tiết (Thời lượng ~5 - 7 phút)

### Phần mở đầu & Bài toán (Khoảng 1 phút)
> *"Em chào thầy/cô và các bạn. Hôm nay Nhóm 4 xin báo cáo Tiến độ 01 của Đề tài 6: **Phát hiện giao dịch gian lận thẻ tín dụng (Credit Card Fraud Detection)**.*
>
> *Trong giai đoạn 1 này, nhóm đã hoàn thành 3 hạng mục theo đúng yêu cầu: Một là làm sạch và phân tích khám phá dữ liệu (EDA); Hai là thiết kế chiến lược tiền xử lý đóng gói thành Pipeline chống rò rỉ dữ liệu; và Ba là xây dựng Notebook huấn luyện các mô hình Baseline đầu tiên.*
>
> *Về đặc thù bài toán: Bộ dữ liệu Kaggle gồm **284,807 giao dịch** với 30 đặc trưng đầu vào (`Time`, `Amount` và 28 biến PCA ẩn danh `V1..V28`). Thách thức lớn nhất của đề tài là **dữ liệu mất cân bằng cực đoan** — giao dịch gian lận chỉ chiếm khoảng **0.17%**. Vì vậy ngay từ đầu, nhóm xác định **không dùng Accuracy** (vì đoán toàn bộ là bình thường cũng đạt 99.83%), mà chọn **PR-AUC**, **Recall** và **F2-Score** làm thước đo cốt lõi."*

---

### Nội dung 1: Làm sạch, Chia dữ liệu & Sơ đồ EDA (Khoảng 2 - 2.5 phút)
*(Chuyển màn hình sang Tab 1: `01_EDA_Preprocessing.ipynb`)*

> *"Đầu tiên, về quy trình làm sạch và chống rò rỉ dữ liệu (Anti-Data Leakage):*
> * *Qua kiểm tra, dữ liệu không có ô khuyết thiếu (`missing = 0`), nhưng phát hiện **1,081 dòng trùng lặp hoàn toàn trên cả 31 cột** (trong đó có 19 ca gian lận bị ghi đúp). Nhóm đã loại bỏ toàn bộ dòng trùng này **trước khi chia Train/Test**, đưa dữ liệu về **283,726 giao dịch duy nhất** (473 ca gian lận - tỷ lệ 0.1667%).*
> * *Ngay sau đó, nhóm thực hiện chia **Stratified Train/Test theo tỷ lệ 80/20**: Tập Train gồm **226,980 dòng** (378 gian lận) và tập Test gồm **56,746 dòng** (95 gian lận). Tập Test được đóng băng hoàn toàn, **100% các biểu đồ EDA dưới đây chỉ phân tích trên tập Train**.*
>
> *(Kéo xuống lướt qua các biểu đồ EDA chính trong Notebook 01)*
> *Từ các sơ đồ EDA trên tập Train, nhóm rút ra **4 phát hiện quan trọng** làm cơ sở cho bước Tiền xử lý:*
> 1. *Ở **Biểu đồ phân phối số tiền (`02_amount_distribution`)**: Cột `Amount` lệch phải rất nặng với nhiều điểm ngoại lai lớn. Đặc biệt ở vùng số tiền rất nhỏ (`< 1 USD`), tỷ lệ gian lận nhô cao — đây là hành vi **Card Testing (quẹt thử thẻ)** của tội phạm.*
> 2. *Ở **Biểu đồ thời gian (`03_time_distribution`)**: Khi quy đổi cột `Time` từ giây sang giờ trong ngày (0 - 24h), tỷ lệ gian lận tăng đột biến vào khung giờ **ban đêm và rạng sáng (0h - 6h)** khi chủ thẻ đang ngủ.*
> 3. *Ở **Biểu đồ xếp hạng KS-Statistic và KDE (`04_ks_ranking`, `05_top_v_kde`)**: Dùng kiểm định phi tham số Kolmogorov-Smirnov để đo độ tách biệt giữa phân phối Gian lận và Bình thường, nhóm tìm ra 4 biến PCA có khả năng phân loại mạnh nhất là **`V14`, `V12`, `V10` và `V17`**.*
> 4. *Ở **Phân tích ngoại lai (Outliers)**: Nhóm chứng minh được rằng các điểm vượt ngưỡng IQR trên các biến như `V14`, `V12` chứa phần lớn các ca gian lận. Do đó chiến lược của nhóm là **không cắt bỏ Outliers**, mà dùng bộ co giãn kháng ngoại lai."*

---

### Nội dung 2: Chiến lược Tiền xử lý & Kiến trúc Pipeline (Khoảng 1.5 - 2 phút)
*(Chuyển màn hình sang Tab 2: `fraud_pipeline.py`)*

> *"Từ 4 phát hiện EDA trên, nhóm đã thiết kế chiến lược tiền xử lý thành module `fraud_pipeline.py` dùng chung cho toàn dự án để đảm bảo tính nhất quán và chống Data Leakage:*
>
> *Pipeline của nhóm sử dụng `imblearn.pipeline.Pipeline` gồm 4 mắt xích:*
> 1. ***Thứ nhất — Kỹ nghệ đặc trưng không trạng thái (`FraudFeatureEngineer`):***
>    * *Hàm `fit()` không học tham số thống kê nào từ dữ liệu, chỉ biến đổi từng dòng độc lập.*
>    * *Biến đổi tiền tệ: Tạo `Amount_log = log1p(Amount)` để giảm lệch phải và cờ nhị phân `Amount_small (Amount < 1)` để bắt hành vi dò thẻ.*
>    * *Biến đổi thời gian: Loại bỏ cột `Time` gốc (vì số giây tuyệt đối không tổng quát hóa được), chuyển thành `Hour`, mã hóa chu kỳ lượng giác `Hour_sin`, `Hour_cos` và chia 4 khung giờ `Period`.*
>    * *Biến đổi PCA: Tạo `V_norm` (chuẩn $L_2$ đo mức bất thường tổng thể) và 4 biến tương tác nhân chéo giữa các biến mạnh nhất: `V14_x_V12`, `V14_x_V10`, `V14_x_V17`, `V12_x_V10`.*
> 2. ***Thứ hai — Chuẩn hóa chuyên biệt bằng `ColumnTransformer` (`build_preprocessor`):***
>    * *Nhóm biến `V` và tương tác: Dùng `SimpleImputer(median)` + `StandardScaler`.*
>    * *Nhóm `Amount` và `Hour`: Dùng `SimpleImputer(median)` + **`RobustScaler`** (dùng Median và IQR để kháng ngoại lai).*
>    * *Biến phân loại `Period`: Dùng `OneHotEncoder(handle_unknown='ignore')`. Tổng cộng sau bước này tạo ra **43 đặc trưng sạch**.*
> 3. ***Thứ ba — Bộ lấy mẫu cân bằng dữ liệu (`Sampler`):*** *Đặt bên trong `imblearn Pipeline` để khi chạy Cross-Validation, các kỹ thuật như `SMOTE` hay `RandomUnderSampler` chỉ tác động lên phần Train của từng Fold, tuyệt đối không chạm vào Validation Fold."*

---

### Nội dung 3: Mã nguồn Notebook chứa Mô hình Baseline đầu tiên (Khoảng 1.5 phút)
*(Chuyển màn hình sang Tab 3: `02_Modeling_Evaluation.ipynb` - Mục Baseline)*

> *"Cuối cùng, ở Notebook `02_Modeling_Evaluation.ipynb`, nhóm đã thiết lập quy trình đánh giá **5-Fold Stratified Cross-Validation** trên tập Train và xây dựng **2 cấp độ mô hình Baseline**:*
>
> 1. ***Cấp độ 1 — Naive Baseline (`DummyClassifier` với chiến lược `prior`):***
>    * *Kết quả: Dù `Accuracy` đạt tới **99.83%**, nhưng `PR-AUC` chỉ đạt **0.0017** (bằng đúng tỷ lệ gian lận gốc) và `Recall = 0%`, `F2 = 0%`.*
>    * *Mô hình này là minh chứng thực nghiệm rõ ràng nhất cho việc tại sao nhóm bác bỏ chỉ số Accuracy.*
> 2. ***Cấp độ 2 — Mô hình Học máy Baseline đầu tiên (`Logistic Regression` mặc định đi qua Pipeline tiền xử lý):***
>    * *Kết quả 5-Fold CV trên tập Train: Đạt **`PR-AUC = 0.8197 ± 0.0335`**, **`ROC-AUC = 0.9806`**, **`Recall = 71.69%`**, **`Precision = 89.61%`** và **`F2-Score = 0.7448`** (thời gian huấn luyện chỉ ~1.3 giây/fold).*
>    * *Như vậy, chỉ với mô hình tuyến tính cơ sở kết hợp với Pipeline kỹ nghệ đặc trưng của nhóm, hệ thống đã bắt được ~71.7% số vụ gian lận.*
>
> *Ngoài ra, nhóm cũng đã bước đầu thử nghiệm 3 chiến lược xử lý mất cân bằng (`class_weight`, `SMOTE`, `Undersampling`) trên Logistic Regression: Kết quả cho thấy `Recall` tăng mạnh từ **71.7% lên 86% – 91.5%**, trong đó `SMOTE` giúp `Logistic Regression` đạt `F2-Score` tối ưu cao nhất (~0.8021).*
>
> *Đây là mốc cơ sở (Benchmark) rất vững chắc. Trong giai đoạn tiếp theo (Milestone 2), nhóm sẽ mở rộng sang các họ mô hình phi tuyến và tập hợp (`k-NN`, `Decision Tree`, `Random Forest`, `XGBoost`), tinh chỉnh siêu tham số, tối ưu hóa ngưỡng quyết định (Threshold Tuning) và triển khai Webapp Demo.*
>
> *Nhóm xin kết thúc phần trình bày Báo cáo tiến độ 01 tại đây, rất mong nhận được góp ý từ thầy/cô ạ!"*

---

## 3. Bảng tra cứu nhanh số liệu (Mang theo khi lên bảng)

| Hạng mục | Con số chính xác trong dự án |
| :--- | :--- |
| **Tổng số dòng ban đầu** | `284,807` dòng (`492` gian lận — `0.1727%`) |
| **Số dòng trùng lặp đã xóa** | `1,081` dòng (trong đó có `19` dòng gian lận trùng) |
| **Dữ liệu sạch sau khi xóa trùng** | `283,726` dòng (`473` gian lận — `0.1667%`) |
| **Tập Train (80% - Stratified)** | `226,980` dòng (`378` gian lận — `0.1665%`) |
| **Tập Test (20% - Stratified, đóng băng)** | `56,746` dòng (`95` gian lận — `0.1674%`) |
| **Số cột đặc trưng** | Gốc: `30` cột $\rightarrow$ Sau `FraudFeatureEngineer`: `41` cột $\rightarrow$ Sau `ColumnTransformer` (One-Hot): `43` cột |
| **Top 4 biến PCA mạnh nhất (theo KS-test)** | `V14`, `V12`, `V10`, `V17` |
| **Baseline 1 (`DummyClassifier`)** | `PR-AUC = 0.0017` \| `Recall = 0.0` \| `Accuracy = 99.83%` |
| **Baseline 2 (`Logistic Regression` mặc định)** | `PR-AUC = 0.8197 ± 0.0335` \| `Recall = 71.69%` \| `Precision = 89.61%` \| `F2 = 0.7448` |
