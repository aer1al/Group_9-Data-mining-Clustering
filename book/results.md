# Kết quả thực nghiệm

<!-- LOCAL_REPRO_BEGIN -->
### Kết quả tái hiện mới nhất trên dữ liệu tác giả

| Dataset | NMI bài báo (%) | NMI nhóm (%) | Sai lệch (điểm %) | Chọn phân hoạch |
|---|---:|---:|---:|---|
| Mice Protein | 51.64 | 51.4653 | 0.1747 | K tự nhiên |
| MNIST-10K | 97.55 | 97.5464 | 0.0036 | Requested-k (oracle) |
| STL-10 | 85.05 | 85.0430 | 0.0070 | K tự nhiên |

- Mice Protein (1077 × 77): biến thể giới hạn khoảng cách lịch sử MATLAB, cài đặt độc lập, không dùng nhãn để chọn ngưỡng. Figure 3: nhóm `351 → 106 → 24 → 8 → 4 → 3`; tham chiếu `351 → 106 → 24 → 8 → 4 → 3`.
- MNIST-10K (10000 × 4096): FINCH không cắt cạnh, dùng requested-k = 10 (oracle); không phải lựa chọn k tự động.
- STL-10 (13000 × 2048): FINCH không cắt cạnh, mức tự nhiên 10 cụm. Chuỗi nhóm `2061 → 177 → 37 → 10 → 2`; chuỗi tham chiếu `2061 → 177 → 37 → 10 → 2`. Đây là đối chứng phân cấp bổ sung, không gọi là đường Figure 3 gốc.
- Nguồn MAT: `ssarfraz/FINCH-Clustering`, revision `3a69169586f23bcec4f420df167549567c07bf07`; mã tải tự động, kiểm tra dữ liệu và SHA-256 trong manifest. MATLAB v7.3 đọc bằng h5py.
- Các số liệu UCI/pixel thô và proxy ở các mục khác là thí nghiệm đối chứng trước đó. Sai lệch NMI không bằng 0 và không chứng minh phân hoạch giống hệt. Hai giao thức (guarded/unpruned) được ghi riêng; biến thể Mice được bổ sung sau khi quan sát sai lệch.
- Kết quả: [Table 2](../results/paper_reproduction/table2.csv), [các cấp phân cụm](../results/paper_reproduction/figure3.csv), [lỗi](../results/paper_reproduction/errors.csv).
- Notebook 15/16: [Table 2](../notebooks/15_paper_table2.py), [Figure 3](../notebooks/16_paper_figure3.py). Link Molab/Colab và W&B mới chưa công bố.
- Chạy lại: `py -3.13 -m src.paper_reproduction`. Kiểm tra: `py -3.13 -m pytest -q` (17 passed trong lần chạy Windows đã ghi nhận); 16 notebook qua kiểm tra cú pháp. Hai notebook mới đã xuất HTML tại local.
<!-- LOCAL_REPRO_END -->

## Đối chứng trước bản cập nhật

## Thực nghiệm Mice theo phân cấp

Bài báo mô tả đường đi trên Mice gồm 6 mức với số cụm `351 → 106 → 24 → 8 → 4 → 3`. Nhóm chạy trên 1.077 mẫu sau khi loại hàng thiếu hơn năm thuộc tính, điền trung vị, chuẩn hóa Z-score và dùng cosine. Nhãn thật chỉ dùng để tính độ đo sau phân cụm.

| Mức | Số cụm bài báo | Số cụm nhóm | NMI nhóm | ARI nhóm | ACC nhóm |
|---:|---:|---:|---:|---:|---:|
| 1 | 351 | 344 | 0.5258 | 0.0301 | 0.0409 |
| 2 | 106 | 114 | 0.6001 | 0.1162 | 0.1161 |
| 3 | 24 | 33 | 0.4930 | 0.1787 | 0.2414 |
| 4 | 8 | 8 | 0.2696 | 0.1107 | 0.3389 |
| 5 | 4 | 2 | 0.0754 | 0.0451 | 0.2145 |
| 6 | 3 | — | — | — | — |

Đường đi của nhóm là `344 → 114 → 33 → 8 → 2`. Chỉ mức có tám cụm trùng số cụm với bài báo; NMI tại mức đó là 0.2696 so với 0.5164 được công bố. Đây là đối chiếu có giới hạn vì giao thức tiền xử lý chưa được xác minh tương đương.

## Kiểm chứng cài đặt

Trên các cấu hình Mice đã thử, nhãn phân cụm của mã nhóm và gói FINCH tham chiếu có ARI bằng 1.0 tại cả mười mức được so sánh. Điều này xác nhận hai cài đặt tạo cùng phân hoạch cho các đầu vào đó; không chứng minh dữ liệu đầu vào hoặc tiền xử lý giống tác giả.

## Thí nghiệm bổ sung

Wine, Digits, Breast Cancer, các bộ dữ liệu khuôn mặt tổng hợp, resampling Digits, ablation và runtime được dùng để kiểm tra hành vi thuật toán. Các kết quả proxy không thay thế thí nghiệm gốc trên đặc trưng ảnh, MNIST quy mô lớn hoặc mô hình CNN của bài báo.

Biểu đồ dùng trực tiếp từ thư mục kết quả gốc của dự án, không tạo thêm bản sao trong sách:

- [Đường NMI theo cấp](../results/figures/hierarchy_nmi.png)
- [Tiền xử lý Mice](../results/figures/mice_preprocess_levels.png)
- [Chiếu PCA của Mice](../results/figures/mice_pca.png)
- [Runtime theo quy mô](../results/figures/runtime_scaling.png)

Chi tiết phương pháp, số liệu và hạn chế nằm trong [báo cáo PDF](../Report.pdf). Bảng số liệu Mice được lưu ở [`results/mice_hierarchy_reproduction.csv`](../results/mice_hierarchy_reproduction.csv).

<!-- MLP300_BEGIN -->
### Cập nhật thực nghiệm MLP (tối đa 300 vòng)

- Một seed: NMI 0.777435 → 0.746122, ACC 0.644407 → 0.516973.
- Ba seed: NMI trung bình 0.777810 (SD 0.010693), ARI 0.634076, ACC 0.677054.
- Kết quả mới chưa đồng bộ lên W&B/Molab; các link cũ là phiên bản trước.
<!-- MLP300_END -->
