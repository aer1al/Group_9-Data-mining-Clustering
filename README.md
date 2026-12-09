<div align="center">

# FINCH — Hierarchical Clustering

**Tái hiện và đánh giá thuật toán phân cụm phân cấp dựa trên láng giềng thứ nhất**

**Nhóm 09 · Khai thác dữ liệu và ứng dụng · HCMUS**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Paper](https://img.shields.io/badge/Paper-CVPR%202019-334155)](paper/paper.pdf)
[![Notebooks](https://img.shields.io/badge/Notebooks-16-0D9488)](notebooks/)
[![Tests](https://img.shields.io/badge/Recorded%20tests-17%20passed-15803D)](tests/)
[![Report](https://img.shields.io/badge/Report-PDF-B91C1C)](Report.pdf)

[Báo cáo khoa học](Report.pdf) · [Bài báo gốc](paper/paper.pdf) · [Mã nguồn FINCH](src/finch.py) · [Google Colab](https://drive.google.com/drive/folders/1frxO5iQsCQKzUheWX82XvxLiJdwasZ-w?usp=sharing) · [Weights & Biases](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction)

</div>

## 1. Tổng quan

Đồ án tái hiện phương pháp FINCH (*First Integer Neighbor Clustering Hierarchy*) của Sarfraz, Sharma và Stiefelhagen (CVPR 2019). FINCH xây dựng các phân hoạch lồng nhau từ quan hệ láng giềng thứ nhất mà không bắt buộc cung cấp trước số cụm. Nhóm tự triển khai thuật toán, đối chiếu kết quả trên đặc trưng do tác giả cung cấp, so sánh với K-Means và Ward, đồng thời khảo sát độ ổn định, ablation và các giới hạn của phương pháp.

**Đóng góp của nhóm:**

- Cài đặt độc lập FINCH và chế độ tùy chọn `requested-k`; kiểm thử tính tương đương của đồ thị Equation 1 và tính lồng nhau của phân hoạch.
- Tái hiện một phần Table 2 trên ba bộ dữ liệu tác giả cung cấp; đối chiếu phân cấp Mice Protein và STL-10.
- Thực nghiệm bổ sung với dữ liệu mới Breast Cancer, nhiễu, chồng lấn, mất cân bằng cụm, pseudo-label MLP và thời gian chạy.
- Cung cấp mã nguồn, dữ liệu kết quả CSV, hình minh họa, 16 notebook marimo, 16 notebook `.ipynb`, bản xuất HTML và liên kết theo dõi thực nghiệm.

## 2. Kết quả nổi bật

### 2.1. Tái hiện trên dữ liệu tác giả

| Dataset | Số mẫu × đặc trưng | K | NMI paper (%) | NMI nhóm (%) | Chênh lệch (điểm %) | Giao thức chọn K |
|---|---:|---:|---:|---:|---:|---|
| Mice Protein | 1.077 × 77 | 8 | 51.64 | 51.4653 | 0.1747 | Mức tự nhiên, có distance guard |
| MNIST-10K | 10.000 × 4.096 | 10 | 97.55 | 97.5464 | 0.0036 | Requested-k (oracle) |
| STL-10 | 13.000 × 2.048 | 10 | 85.05 | 85.0430 | 0.0070 | Mức tự nhiên, không cắt cạnh |

Nguồn: [Table 2 — kết quả CSV](results/paper_reproduction/table2.csv) · [Phân cấp CSV](results/paper_reproduction/figure3.csv) · [Lỗi tải/chạy](results/paper_reproduction/errors.csv).

| Dataset | Chuỗi số cụm của nhóm | Chuỗi tham chiếu |
|---|---|---|
| Mice Protein | 351 → 106 → 24 → 8 → 4 → 3 | 351 → 106 → 24 → 8 → 4 → 3 |
| STL-10 | 2061 → 177 → 37 → 10 → 2 | 2061 → 177 → 37 → 10 → 2 |

![Phân cấp và độ tinh khiết trên dữ liệu tác giả](results/paper_reproduction/figure3.png)

*Hình: số cụm và purity theo cấp. STL-10 là đối chứng phân cấp bổ sung, không phải đường Figure 3 gốc.*

> **Phạm vi tái hiện:** NMI gần giá trị công bố không chứng minh phân hoạch giống hệt hoặc giao thức trùng tuyệt đối. Mice sử dụng biến thể distance guard lịch sử MATLAB, được bổ sung sau khi quan sát sai lệch; giới hạn khoảng cách không được chọn bằng nhãn hay NMI. MNIST-10K dùng số lớp thật làm K trong chế độ oracle, không phải kết quả tự động xác định số cụm. MNIST-10K và STL-10 dùng FINCH không cắt cạnh.

### 2.2. Ablation và độ ổn định

Nghiên cứu nhiễu trên Wine (8 seed mỗi mức):

|   sigma |   mean_NMI |   sd_NMI |   mean_ARI |   mean_ACC |   mean_pred_k |   runs |
|--------:|-----------:|---------:|-----------:|-----------:|--------------:|-------:|
|   0.000 |      0.709 |    0.000 |      0.726 |      0.904 |         3.000 |  8.000 |
|   0.150 |      0.696 |    0.087 |      0.650 |      0.817 |         2.625 |  8.000 |
|   0.300 |      0.687 |    0.054 |      0.655 |      0.823 |         3.000 |  8.000 |
|   0.600 |      0.616 |    0.092 |      0.562 |      0.755 |         3.000 |  8.000 |

![Ablation nhiều seed](results/full_scope/multiseed_ablation.png)

NMI trung bình giảm khi mức nhiễu tăng trong thí nghiệm này; độ lệch chuẩn khác 0 cho thấy kết quả phụ thuộc seed. Nhóm không suy rộng thành quy luật đơn điệu ở từng lần chạy. Các khảo sát mở rộng được lưu trong [results/rigorous/](results/rigorous/).

### 2.3. Pseudo-label MLP (tối đa 300 vòng lặp)

| Phương pháp | Số cụm | NMI | ARI | ACC |
|---|---:|---:|---:|---:|
| FINCH trước MLP | 19 | 0.777435 | 0.631606 | 0.644407 |
| FINCH sau MLP | 28 | 0.746122 | 0.557252 | 0.516973 |

Ba seed sau MLP: NMI trung bình 0.777810 (SD 0.010693), ARI trung bình 0.634076, ACC trung bình 0.677054. Kết quả chưa đủ để khẳng định MLP cải thiện ổn định; một seed cho thấy chất lượng giảm. Đây là thí nghiệm tương tự Table 6, không phải tái hiện mô hình deep clustering gốc.

Nguồn: [Table 6 analogue](results/full_scope/05_table6_deep_proxy.csv) · [Tổng hợp nhiều seed](results/rigorous/03_deep_multiseed_summary.csv).

### 2.4. So sánh và phân tích bổ sung

| Nội dung | Kết quả |
|---|---|
| FINCH, K-Means, Ward | [So sánh chính](results/01_main_comparison.csv) |
| Ablation các thành phần | [Ablation](results/02_ablation.csv) |
| Dataset mới Breast Cancer | [Kết quả](results/03_new_dataset.csv) |
| Table 2–4 trên dữ liệu đối chứng | [Bảng và biểu đồ](results/full_scope/) |
| Runtime | [Runtime đa lần chạy](results/full_scope/04_table5_runtime_summary.csv) · [Fair runtime](results/rigorous/04_fair_runtime_summary.csv) |
| Độ ổn định láng giềng | [Kết quả](results/rigorous/01_neighbor_noise_summary.csv) |
| Chồng lấn và mất cân bằng | [Kết quả](results/rigorous/02_overlap_imbalance_summary.csv) |

Các độ đo NMI, ARI, ACC (ghép nhãn Hungarian), Silhouette và thời gian chạy được sử dụng tùy thí nghiệm. Khi diễn giải NMI/ACC, cần xem thêm số cụm: FINCH có thể tạo quá nhiều cụm; kết quả cao trên dữ liệu Gaussian tổng hợp không chứng minh khả năng nhận dạng khuôn mặt thực tế.

## 3. Phương pháp

Với $\kappa_i$ là chỉ số láng giềng gần nhất khác chính nó của điểm $i$, đồ thị FINCH được xác định theo Equation 1:

$$
A(i,j)=\begin{cases}
1,& j=\kappa_i\;\text{hoặc}\;i=\kappa_j\;\text{hoặc}\;\kappa_i=\kappa_j,\\
0,&\text{ngược lại}.
\end{cases}
$$

```mermaid
graph LR
    A[Ma trận đặc trưng] --> B[Tìm láng giềng thứ nhất]
    B --> C[Thành phần liên thông]
    C --> D[Phân hoạch]
    D --> E[Tính centroid]
    E --> B
    D --> F[Các cấp phân cụm]
```

Trong trường hợp không cắt cạnh, union-find trên các cạnh láng giềng trực tiếp cho cùng thành phần liên thông với đồ thị đầy đủ; test `test_implicit_edges_equal_literal_equation` kiểm tra tính tương đương này. Biến thể distance guard cần đồ thị đầy đủ trước khi lọc cạnh. Chế độ chọn cấp bằng Silhouette không sử dụng nhãn; chế độ `requested-k` sử dụng K được cung cấp và được báo cáo riêng.

- [Cài đặt thuật toán](src/finch.py) · [Độ đo](src/metrics.py) · [Kiểm thử](tests/) · [Tái hiện dữ liệu tác giả](src/paper_reproduction.py)

## 4. Dữ liệu và nguồn gốc

**Dữ liệu đặc trưng do tác giả cung cấp:** Mice Protein, MNIST-10K và STL-10 lấy từ [FINCH-Clustering](https://github.com/ssarfraz/FINCH-Clustering), revision `3a69169586f23bcec4f420df167549567c07bf07` trong kết quả đã lưu. Tệp MAT, kích thước, nhãn và SHA-256 được ghi nhận trong [manifest](data/external/author_finch/). Mã đọc MATLAB v7.3 bằng `h5py`; nếu không tải hoặc kiểm tra được dữ liệu, chương trình báo lỗi thay vì thay bằng proxy. Khi tải mới, mã hiện truy vấn revision của nguồn; cần đối chiếu manifest với revision/hash đã công bố để xác nhận đúng bản dữ liệu.

**Dữ liệu đối chứng và mở rộng:**

| Bộ dữ liệu | Trang dữ liệu công khai | Nguồn tải được sử dụng trong mã |
|---|---|---|
| Mice Protein Expression | [Kaggle — Mice Protein Expression](https://www.kaggle.com/datasets/ruslankl/mice-protein-expression) · [Nguồn gốc UCI](https://archive.ics.uci.edu/dataset/342/mice+protein+expression) | [Bản sao CSV công khai](https://raw.githubusercontent.com/abidlabs/contrastive/master/experiments/datasets/Data_Cortex_Nuclear.csv) |
| MNIST (test split, 10.000 ảnh) | [Hugging Face — MNIST](https://huggingface.co/datasets/ylecun/mnist) | [Tệp MNIST do TensorFlow lưu trữ](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) |
| Wine, Digits, Breast Cancer | [scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html) | Các hàm `load_wine`, `load_digits`, `load_breast_cancer` |

Mice UCI (1.080 mẫu, 77 đặc trưng sau xử lý) khác Mice MAT (1.077 mẫu); MNIST pixel thô (784 đặc trưng) khác MNIST-10K MAT (4.096 đặc trưng). Wine, Digits, Wisconsin Breast Cancer, Gaussian tổng hợp và Digits lấy mẫu lại dùng cho đánh giá bổ sung, không được xem là các benchmark gốc tương đương. Nhóm không tự host lại dữ liệu. Kaggle/Hugging Face là trang tham khảo; mã tải từ địa chỉ thực tế được ghi trong bảng.

## 5. Notebook và thực nghiệm trực tuyến

[Thư mục Google Colab](https://drive.google.com/drive/folders/1frxO5iQsCQKzUheWX82XvxLiJdwasZ-w?usp=sharing) · [W&B project](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction)

| Notebook marimo | Nội dung | Molab | W&B | Bản lưu trong repo |
|---|---|---|---|---|
| [01_main_experiments.py](notebooks/01_main_experiments.py) | So sánh FINCH, K-Means và Ward | [Notebook 01](https://molab.marimo.io/notebooks/nb_iFXYfST9xGwUiLuWy8GHVw) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/h2hc5yci) | [Colab](notebooks/colab/01_main_experiments.ipynb) · [HTML](results/notebook_exports/01_main_experiments.html) |
| [02_ablation_study.py](notebooks/02_ablation_study.py) | Ablation các thành phần FINCH | [Notebook 02](https://molab.marimo.io/notebooks/nb_oLykQE7Nh1L2Kmz1NRvFAD) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/sjov3ywu) | [Colab](notebooks/colab/02_ablation_study.ipynb) · [HTML](results/notebook_exports/02_ablation_study.html) |
| [03_new_dataset.py](notebooks/03_new_dataset.py) | Dữ liệu Breast Cancer | [Notebook 03](https://molab.marimo.io/notebooks/nb_dHQgg1e9saukKEgJFUgoLo) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/cnwyit7r) | [Colab](notebooks/colab/03_new_dataset.ipynb) · [HTML](results/notebook_exports/03_new_dataset.html) |
| [04_original_paper_datasets.py](notebooks/04_original_paper_datasets.py) | Mice Protein và MNIST 10K | [Notebook 04](https://molab.marimo.io/notebooks/nb_TBFDGkYGPhuWr18etN6Ywt) | [Mice](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/mnedynie) · [MNIST](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/6sce7num) | [Colab](notebooks/colab/04_original_paper_datasets.ipynb) · [HTML](results/notebook_exports/04_original_paper_datasets.html) |
| [05_table2_small_offline.py](notebooks/05_table2_small_offline.py) | Đối chiếu Table 2 trên dữ liệu thay thế | [Notebook 05](https://molab.marimo.io/notebooks/nb_omeorRj6TMdR3Ljpcjvc93) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/yv3psxeg) | [Colab](notebooks/colab/05_table2_small_offline.ipynb) · [HTML](results/notebook_exports/05_table2_small_offline.html) |
| [06_table3_faces_proxy.py](notebooks/06_table3_faces_proxy.py) | Thực nghiệm tương tự Table 3 | [Notebook 06](https://molab.marimo.io/notebooks/nb_EQuaYM8ZCi4tSwHhr5n9Td) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/gvzz9r2n) | [Colab](notebooks/colab/06_table3_faces_proxy.ipynb) · [HTML](results/notebook_exports/06_table3_faces_proxy.html) |
| [07_table4_large_proxy.py](notebooks/07_table4_large_proxy.py) | Khảo sát quy mô dữ liệu, tương tự Table 4 | [Notebook 07](https://molab.marimo.io/notebooks/nb_4nJvCFspNLXJ5mtYbBBSUY) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/fo14ikl2) | [Colab](notebooks/colab/07_table4_large_proxy.ipynb) · [HTML](results/notebook_exports/07_table4_large_proxy.html) |
| [08_table5_runtime.py](notebooks/08_table5_runtime.py) | So sánh thời gian thực thi | [Notebook 08](https://molab.marimo.io/notebooks/nb_UqfmhnXUqN9KG38dNVQZZV) | [Thí nghiệm](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/hl1g1xa0) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/tg50jv49) | [Colab](notebooks/colab/08_table5_runtime.ipynb) · [HTML](results/notebook_exports/08_table5_runtime.html) |
| [09_table6_deep_proxy.py](notebooks/09_table6_deep_proxy.py) | Deep clustering bằng pseudo-label MLP | [Notebook 09](https://molab.marimo.io/notebooks/nb_3XwLcwpcQezNfDPTsqViD4) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/xrwgva51) | [Colab](notebooks/colab/09_table6_deep_proxy.ipynb) · [HTML](results/notebook_exports/09_table6_deep_proxy.html) |
| [10_multiseed_ablation.py](notebooks/10_multiseed_ablation.py) | Ablation trên nhiều seed | [Notebook 10](https://molab.marimo.io/notebooks/nb_PDLaE9nsVtSaV2mDLZDdk4) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/q7j9wps8) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/l2phpu7k) | [Colab](notebooks/colab/10_multiseed_ablation.ipynb) · [HTML](results/notebook_exports/10_multiseed_ablation.html) |
| [11_neighbor_stability.py](notebooks/11_neighbor_stability.py) | Độ ổn định láng giềng thứ nhất | [Notebook 11](https://molab.marimo.io/notebooks/nb_xWeFypLusmcQKj8kKSYfgZ) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/llf1o226) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/b6ifu5p5) | [Colab](notebooks/colab/11_neighbor_stability.ipynb) · [HTML](results/notebook_exports/11_neighbor_stability.html) |
| [12_overlap_imbalance.py](notebooks/12_overlap_imbalance.py) | Chồng lấn và mất cân bằng cụm | [Notebook 12](https://molab.marimo.io/notebooks/nb_7BxyxTEZWam9DhJ2q6f9v9) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/z4uglx1n) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/vy42f64q) | [Colab](notebooks/colab/12_overlap_imbalance.ipynb) · [HTML](results/notebook_exports/12_overlap_imbalance.html) |
| [13_deep_multiseed.py](notebooks/13_deep_multiseed.py) | Pseudo-label MLP trên nhiều seed | [Notebook 13](https://molab.marimo.io/notebooks/nb_XeugQbS2DRCPTVr8Sd68sr) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/ullr3ot2) | [Colab](notebooks/colab/13_deep_multiseed.ipynb) · [HTML](results/notebook_exports/13_deep_multiseed.html) |
| [14_fair_runtime.py](notebooks/14_fair_runtime.py) | So sánh runtime cùng cấu hình | [Notebook 14](https://molab.marimo.io/notebooks/nb_AhBnGKniVGswRDN81tK22T) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/ahlpipbs) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/y3r3jyza) | [Colab](notebooks/colab/14_fair_runtime.ipynb) · [HTML](results/notebook_exports/14_fair_runtime.html) |
| [15_paper_table2.py](notebooks/15_paper_table2.py) | Table 2, dữ liệu tác giả | [Molab](https://molab.marimo.io/notebooks/nb_4doKYxFiRDZy9uQrBjQDhL) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/3xeckwzd) | [Colab](notebooks/colab/15_paper_table2.ipynb) · [HTML](results/notebook_exports/15_paper_table2.html) |
| [16_paper_figure3.py](notebooks/16_paper_figure3.py) | Figure 3 và đối chứng STL-10 | [Molab](https://molab.marimo.io/notebooks/nb_VQhTnPXvyR2Gb9NqLf1xBK) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/jsk94skr) | [Colab](notebooks/colab/16_paper_figure3.ipynb) · [HTML](results/notebook_exports/16_paper_figure3.html) |

Bản `.ipynb` có thể mở hoặc tải lên Google Colab. Bản HTML có thể tải xuống và mở trong trình duyệt. Việc có liên kết không đồng nghĩa đã xác nhận quyền truy cập ẩn danh; người dùng có thể sử dụng các bản lưu trong repository nếu nền tảng ngoài yêu cầu đăng nhập.

## 6. Cài đặt và tái lập

Môi trường ghi nhận: **Python 3.13.17**, **Windows 11**, **NumPy 2.3.5** ([CSV môi trường](results/rigorous/00_machine_environment.csv)). Các dependency nằm trong [requirements.txt](requirements.txt); hiện quy định phiên bản tối thiểu, không phải lockfile chính xác. Các lệnh sau dùng Windows PowerShell, không cần tạo virtual environment.

### 6.1. Clone và kiểm tra nhanh

```powershell
git clone https://github.com/aer1al/Group_9-Data-mining-Clustering.git
cd Group_9-Data-mining-Clustering
py -3.13 -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
$env:WANDB_MODE = 'disabled'
py -3.13 -m pytest -q
py -3.13 -m scripts.check_project
```

Kết quả kiểm thử đã ghi nhận: **17 passed**; 16 notebook đã qua kiểm tra cú pháp. Repository có 16 bản `.ipynb` và 16 bản HTML; kiểm tra cú pháp không thay thế việc thực thi từng notebook.

### 6.2. Chạy lại kết quả chính trên dữ liệu tác giả

```powershell
py -3.13 -m src.paper_reproduction
```

Chương trình cần kết nối Internet khi chưa có MAT. Kiểm tra [errors.csv](results/paper_reproduction/errors.csv) sau khi chạy; xác nhận đủ cả ba dataset và so sánh revision/hash. Kết quả được ghi vào `results/paper_reproduction/`.

### 6.3. Chạy thực nghiệm bổ sung

```powershell
$env:RUN_MNIST_10K = '1'
py -3.13 -m scripts.download_datasets --only both
py -3.13 -m scripts.run_all
py -3.13 -m scripts.run_full_scope
py -3.13 -m scripts.run_rigorous
py -3.13 -m scripts.run_original --dataset mice
py -3.13 -m scripts.run_original --dataset mnist10k
```

### 6.4. Mở notebook tương tác

```powershell
py -3.13 -m marimo edit notebooks/15_paper_table2.py
```

Để chạy và xuất HTML cho toàn bộ notebook:

```powershell
New-Item -ItemType Directory -Force 'results/notebook_exports' | Out-Null
Get-ChildItem .\notebooks\*.py | Sort-Object Name | ForEach-Object {
    py -3.13 -m marimo export html $_.FullName -o "results/notebook_exports/$($_.BaseName).html" --force
    if ($LASTEXITCODE -ne 0) { throw "Notebook failed: $($_.Name)" }
}
```

W&B được tắt mặc định trong các lệnh tái lập để không tạo run mới hoặc cần tài khoản. Các run đã công bố có liên kết ở mục 5. Thời gian chạy phụ thuộc cấu hình máy, đặc biệt ở các dataset có số mẫu và chiều đặc trưng lớn.

## 7. Cấu trúc repository

```text
Group_9-Data-mining-Clustering/
├── README.md              # Hướng dẫn và kết quả chính
├── Report.pdf             # Báo cáo khoa học
├── requirements.txt       # Thư viện Python
├── paper/paper.pdf        # Bài báo gốc
├── src/                   # FINCH, dữ liệu, độ đo, thí nghiệm
├── scripts/               # Tải dữ liệu, kiểm tra và chạy thí nghiệm
├── notebooks/             # 16 notebook marimo
│   └── colab/             # 16 notebook Jupyter/Colab
├── tests/                 # Kiểm thử thuật toán
├── data/                  # Manifest dữ liệu tác giả
├── results/               # CSV, hình minh họa và bản xuất HTML
│   ├── paper_reproduction/
│   ├── full_scope/
│   ├── rigorous/
│   └── notebook_exports/
├── report/                # Nguồn LaTeX của báo cáo
└── book/                  # Jupyter Book bổ sung
```

## 8. Giới hạn và khả năng tái hiện

- Chỉ tái hiện một phần benchmark gốc trên dữ liệu tác giả; Tables 3–6 chủ yếu được khảo sát bằng dữ liệu hoặc phương pháp đối chứng. Không tuyên bố chạy bộ MNIST 8,1 triệu mẫu hoặc dữ liệu khuôn mặt gốc.
- Không đánh đồng mức tự nhiên, chọn cấp bằng Silhouette và chế độ oracle; kết quả cùng K không chứng minh chất lượng tự động xác định K.
- Distance guard của Mice là biến thể lịch sử được khảo sát bổ sung, không phải giao thức chung của tất cả dataset.
- Tìm láng giềng brute-force và phép tính khoảng cách dày trong distance guard có giới hạn về bộ nhớ, thời gian; runtime chỉ có ý nghĩa trong điều kiện đo được công bố.
- Kết quả MLP nhiều seed chưa chứng minh cải thiện ổn định. Proxy và dữ liệu tổng hợp không được dùng để tính sai lệch trực tiếp so với kết quả paper gốc.

## 9. Đối chiếu nội dung đồ án

| Nội dung | Bằng chứng |
|---|---|
| Bối cảnh, phương pháp, đóng góp, phê bình | [Báo cáo](Report.pdf), [mã nguồn](src/finch.py) |
| Cài đặt và kiểm thử độc lập | [FINCH](src/finch.py), [tests](tests/) |
| Thực nghiệm cốt lõi và phân tích sai lệch | [Notebook 15](notebooks/15_paper_table2.py), [Notebook 16](notebooks/16_paper_figure3.py), [CSV](results/paper_reproduction/) |
| Ablation và thử nghiệm dữ liệu mới | [Notebook 02](notebooks/02_ablation_study.py), [Notebook 03](notebooks/03_new_dataset.py), [Notebook 11](notebooks/11_neighbor_stability.py) |
| Tính ổn định, runtime và thực nghiệm bổ sung | [Notebook 12–14 và các notebook khác](notebooks/), [CSV](results/rigorous/) |
| Tài liệu và khả năng tái lập | [requirements](requirements.txt), [scripts](scripts/), [HTML](results/notebook_exports/), [W&B](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction) |

Đề bài: [Clustering Paper Project — HCMUS](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/). Bảng trên là đối chiếu bằng chứng của nhóm, không phải kết quả chấm điểm chính thức.

## 10. Thành viên và phân công

| Họ và tên | MSSV | Nội dung thực hiện |
|---|---|---|
| Thiều Quang | 24127114 | Cài đặt FINCH, chuẩn bị dữ liệu, thiết kế và chạy thí nghiệm, xây dựng notebook marimo, đánh giá kết quả và thiết lập Weights & Biases  |
| Tôn Thất Việt Khoa | 24127190 | Phụ trách thực nghiệm trên Google Colab: thiết lập môi trường chạy, trình bày kết quả phân cụm bằng bảng và biểu đồ và tổng hợp báo cáo. |

## 11. Tài liệu tham khảo

M. Saquib Sarfraz, Vivek Sharma, Rainer Stiefelhagen. *Efficient Parameter-Free Clustering Using First Neighbor Relations*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 8934–8943.

- [CVF Open Access](https://openaccess.thecvf.com/content_CVPR_2019/html/Sarfraz_Efficient_Parameter-Free_Clustering_Using_First_Neighbor_Relations_CVPR_2019_paper.html) · [DOI](https://doi.org/10.1109/CVPR.2019.00914) · [PDF trong repository](paper/paper.pdf)
- [Repository tác giả (nguồn dữ liệu)](https://github.com/ssarfraz/FINCH-Clustering) · [Giao thức MATLAB lịch sử](https://github.com/QinghaiZheng1992/FINCH-Clustering-OLD/tree/master/matlab)
- [marimo](https://marimo.io/) · [Molab](https://molab.marimo.io/) · [Weights & Biases](https://wandb.ai/)

Theo xác nhận của nhóm, bài báo đã được giảng viên chấp thuận và không trùng đăng ký với nhóm khác. Phần triển khai trong `src/finch.py` do nhóm tự xây dựng theo công thức và thuật toán của bài báo.
