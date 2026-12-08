# Group 09 — Tái hiện và đánh giá thuật toán FINCH

**Học phần:** Khai thác dữ liệu và ứng dụng — Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  
**Bài báo nghiên cứu:** M. S. Sarfraz, V. Sharma và R. Stiefelhagen, *Efficient Parameter-Free Clustering Using First Neighbor Relations*, CVPR 2019.

**Tài liệu và mã nguồn:** [Báo cáo (PDF)](Report.pdf) · [Bài báo gốc](paper/paper.pdf) · [Cài đặt FINCH](src/finch.py) · [Notebook marimo](notebooks/) · [Kết quả trên Weights & Biases](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction)

## 1. Giới thiệu

Đồ án nghiên cứu và cài đặt thuật toán phân cụm phân cấp FINCH (*First Integer Neighbor Clustering Hierarchy*), dựa trên quan hệ láng giềng gần nhất để hình thành các phân hoạch mà không cần chỉ định trước số cụm. Phần thực nghiệm đánh giá FINCH với K-Means và Ward, sử dụng các độ đo NMI, ARI, ACC, Silhouette và thời gian thực thi. Ngoài các thí nghiệm chính, nhóm thực hiện nghiên cứu ablation, kiểm tra độ ổn định và khảo sát ảnh hưởng của dữ liệu đầu vào.

## 2. Thành viên và phân công

| Họ và tên | MSSV | Nội dung thực hiện |
|---|---|---|
| Thiều Quang | 24127114 | Cài đặt FINCH, chuẩn bị dữ liệu, thiết kế và chạy thí nghiệm, xây dựng notebook marimo, đánh giá kết quả và thiết lập Weight & Bias  |
| Tôn Thất Việt Khoa | 24127190 | Phụ trách thực nghiệm trên Google Colab: thiết lập môi trường chạy, trình bày kết quả phân cụm bằng bảng và biểu đồ và tổng hợp báo cáo. |

## 3. Cấu trúc dự án

```text
Group_9/
├── README.md                 # Giới thiệu, hướng dẫn và liên kết thực nghiệm
├── Report.pdf                # Báo cáo khoa học
├── requirements.txt          # Thư viện Python
├── paper/paper.pdf           # Bài báo FINCH gốc
├── notebooks/                # 16 notebook marimo
├── src/                      # Cài đặt FINCH, dữ liệu, độ đo, thí nghiệm
├── scripts/                  # Chương trình chạy và chuẩn bị dữ liệu
├── tests/                    # Kiểm thử mã nguồn
├── data/                     # Dữ liệu thực nghiệm
├── results/                  # Bảng CSV và hình minh họa
├── report/                   # Nguồn LaTeX của Report.pdf
└── book/                     # Jupyter Book bổ sung
```

## 4. Cài đặt và tái lập kết quả

Yêu cầu **Python 3.13**. Các lệnh dưới đây thực thi trong **Windows PowerShell**, tại thư mục gốc `Group_9`.

```powershell
py -3.13 -m pip install -r requirements.txt
$python = (py -3.13 -c "import sys; print(sys.executable)")

$env:PYTHONPATH = (Get-Location).Path
$env:WANDB_MODE = 'disabled'
$env:RUN_MNIST_10K = '1'

& $python -m scripts.download_datasets --only both
& $python -m pytest -q
& $python -m scripts.run_all
& $python -m scripts.run_full_scope
& $python -m scripts.run_rigorous
& $python -m scripts.run_original --dataset mice
& $python -m scripts.run_original --dataset mnist10k
```

Để thực thi toàn bộ notebook và xuất bản HTML ở máy cục bộ:

```powershell
New-Item -ItemType Directory -Force 'results/notebook_exports' | Out-Null
Get-ChildItem .\notebooks\*.py | Sort-Object Name | ForEach-Object {
    & $python -m marimo export html $_.FullName `
        -o "results/notebook_exports/$($_.BaseName).html" --force
    if ($LASTEXITCODE -ne 0) { throw "Notebook failed: $($_.Name)" }
}
```

Kết quả được lưu tại `results/`. Bản cập nhật: 17/17 bài kiểm thử Python; 16 notebook qua kiểm tra cú pháp. Hai notebook mới đã xuất HTML cục bộ.

## 5. Notebook marimo và kết quả trực tuyến

**Google Colab:** [Group 9 — FINCH Reproduction](https://drive.google.com/drive/folders/1frxO5iQsCQKzUheWX82XvxLiJdwasZ-w?usp=sharing)

**W&B project:** [Group 9 — FINCH Reproduction](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction)

| Notebook | Thí nghiệm | Molab | W&B |
|---|---|---|---|
| [01_main_experiments.py](notebooks/01_main_experiments.py) | So sánh FINCH, K-Means và Ward | [Notebook 01](https://molab.marimo.io/notebooks/nb_iFXYfST9xGwUiLuWy8GHVw) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/h2hc5yci) |
| [02_ablation_study.py](notebooks/02_ablation_study.py) | Ablation các thành phần FINCH | [Notebook 02](https://molab.marimo.io/notebooks/nb_oLykQE7Nh1L2Kmz1NRvFAD) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/sjov3ywu) |
| [03_new_dataset.py](notebooks/03_new_dataset.py) | Dữ liệu Breast Cancer | [Notebook 03](https://molab.marimo.io/notebooks/nb_dHQgg1e9saukKEgJFUgoLo) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/cnwyit7r) |
| [04_original_paper_datasets.py](notebooks/04_original_paper_datasets.py) | Mice Protein và MNIST 10K | [Notebook 04](https://molab.marimo.io/notebooks/nb_TBFDGkYGPhuWr18etN6Ywt) | [Mice](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/mnedynie) · [MNIST](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/6sce7num) |
| [05_table2_small_offline.py](notebooks/05_table2_small_offline.py) | Đối chiếu Table 2 trên dữ liệu thay thế | [Notebook 05](https://molab.marimo.io/notebooks/nb_omeorRj6TMdR3Ljpcjvc93) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/yv3psxeg) |
| [06_table3_faces_proxy.py](notebooks/06_table3_faces_proxy.py) | Thực nghiệm tương tự Table 3 | [Notebook 06](https://molab.marimo.io/notebooks/nb_EQuaYM8ZCi4tSwHhr5n9Td) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/gvzz9r2n) |
| [07_table4_large_proxy.py](notebooks/07_table4_large_proxy.py) | Khảo sát quy mô dữ liệu, tương tự Table 4 | [Notebook 07](https://molab.marimo.io/notebooks/nb_4nJvCFspNLXJ5mtYbBBSUY) | [Kết quả](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/fo14ikl2) |
| [08_table5_runtime.py](notebooks/08_table5_runtime.py) | So sánh thời gian thực thi | [Notebook 08](https://molab.marimo.io/notebooks/nb_UqfmhnXUqN9KG38dNVQZZV) | [Thí nghiệm](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/hl1g1xa0) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/tg50jv49) |
| [09_table6_deep_proxy.py](notebooks/09_table6_deep_proxy.py) | Deep clustering bằng pseudo-label MLP | [Notebook 09](https://molab.marimo.io/notebooks/nb_3XwLcwpcQezNfDPTsqViD4) | [Ket qua W&B](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/xrwgva51) |
| [10_multiseed_ablation.py](notebooks/10_multiseed_ablation.py) | Ablation trên nhiều seed | [Notebook 10](https://molab.marimo.io/notebooks/nb_PDLaE9nsVtSaV2mDLZDdk4) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/q7j9wps8) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/l2phpu7k) |
| [11_neighbor_stability.py](notebooks/11_neighbor_stability.py) | Độ ổn định láng giềng thứ nhất | [Notebook 11](https://molab.marimo.io/notebooks/nb_xWeFypLusmcQKj8kKSYfgZ) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/llf1o226) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/b6ifu5p5) |
| [12_overlap_imbalance.py](notebooks/12_overlap_imbalance.py) | Chồng lấn và mất cân bằng cụm | [Notebook 12](https://molab.marimo.io/notebooks/nb_7BxyxTEZWam9DhJ2q6f9v9) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/z4uglx1n) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/vy42f64q) |
| [13_deep_multiseed.py](notebooks/13_deep_multiseed.py) | Pseudo-label MLP trên nhiều seed | [Notebook 13](https://molab.marimo.io/notebooks/nb_XeugQbS2DRCPTVr8Sd68sr) | [Ket qua W&B](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/ullr3ot2) |
| [14_fair_runtime.py](notebooks/14_fair_runtime.py) | So sánh runtime cùng cấu hình | [Notebook 14](https://molab.marimo.io/notebooks/nb_AhBnGKniVGswRDN81tK22T) | [Dữ liệu](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/ahlpipbs) · [Tổng hợp](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/y3r3jyza) |
| [15_paper_table2.py](notebooks/15_paper_table2.py) | Table 2, dữ liệu tác giả | [Molab](https://molab.marimo.io/notebooks/nb_4doKYxFiRDZy9uQrBjQDhL) | [Ket qua W&B](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/3xeckwzd) |
| [16_paper_figure3.py](notebooks/16_paper_figure3.py) | Figure 3 và đối chứng STL-10 | [Molab](https://molab.marimo.io/notebooks/nb_VQhTnPXvyR2Gb9NqLf1xBK) | [Ket qua W&B](https://forge.coreweave.com/wandb/thieuquang01082006-university-of-science-vnu-hcm/group9-finch-reproduction/runs/jsk94skr) |

## 6. Dữ liệu và phạm vi thực nghiệm

### Nguồn dữ liệu công khai

| Bộ dữ liệu | Trang dữ liệu công khai | Nguồn tải được sử dụng trong mã |
|---|---|---|
| Mice Protein Expression | [Kaggle — Mice Protein Expression](https://www.kaggle.com/datasets/ruslankl/mice-protein-expression) · [Nguồn gốc UCI](https://archive.ics.uci.edu/dataset/342/mice+protein+expression) | [Bản sao CSV công khai](https://raw.githubusercontent.com/abidlabs/contrastive/master/experiments/datasets/Data_Cortex_Nuclear.csv) |
| MNIST (test split, 10.000 ảnh) | [Hugging Face — MNIST](https://huggingface.co/datasets/ylecun/mnist) | [Tệp MNIST do TensorFlow lưu trữ](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) |
| Wine, Digits, Breast Cancer | [scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html) | Các hàm `load_wine`, `load_digits`, `load_breast_cancer` |

Nhóm sử dụng các bộ dữ liệu đã được công bố công khai và **không tự host lại dữ liệu**. Hai liên kết Kaggle/Hugging Face ở trên cung cấp trang tham khảo cho các bộ dữ liệu tương ứng; chương trình hiện tại tải bản dữ liệu từ những địa chỉ ghi tại cột cuối. Quá trình tải và kiểm tra tệp được cài đặt trong `src/data.py` và gọi bởi `scripts/download_datasets.py`. Để chuẩn bị lại dữ liệu Mice và MNIST:

```powershell
py -3.13 -m scripts.download_datasets --only both
```

Dữ liệu thực nghiệm bao gồm **Mice Protein** (1.080 mẫu, 77 đặc trưng sau tiền xử lý), **MNIST 10K** (10.000 ảnh, 784 giá trị pixel), cùng Wine, Digits và Breast Cancer từ scikit-learn. Các thí nghiệm ablation và đánh giá độ ổn định được thực hiện trên nhiều cấu hình và seed.

Một số thí nghiệm đối chiếu Tables 2–6 sử dụng dữ liệu thay thế hoặc quy trình mô phỏng. Riêng MNIST 10K sử dụng **pixel thô**, không phải đặc trưng CNN của bài báo gốc. Vì vậy, kết quả này phục vụ đánh giá và phân tích thuật toán, **không được diễn giải là tái hiện cùng điều kiện toàn bộ các benchmark của tác giả**. Nguồn dữ liệu và giao thức xử lý được trình bày tại các mục nguồn dữ liệu và tái hiện trong README này.

Báo cáo khoa học chi tiết, bảng kết quả và phân tích sai khác được trình bày trong [Report.pdf](Report.pdf). Thư mục `book/` chứa Jupyter Book để hỗ trợ trình bày học thuật.


## 7. Tái hiện bổ sung với dữ liệu tác giả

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
- Kết quả: [Table 2](results/paper_reproduction/table2.csv), [các cấp phân cụm](results/paper_reproduction/figure3.csv), [lỗi](results/paper_reproduction/errors.csv).
- Notebook 15/16: [Table 2](notebooks/15_paper_table2.py), [Figure 3](notebooks/16_paper_figure3.py). Link Molab/Colab và W&B mới chưa công bố.
- Chạy lại: `py -3.13 -m src.paper_reproduction`. Kiểm tra: `py -3.13 -m pytest -q` (17 passed trong lần chạy Windows đã ghi nhận); 16 notebook qua kiểm tra cú pháp. Hai notebook mới đã xuất HTML tại local.
<!-- LOCAL_REPRO_END -->

- [Notebook 15 — Table 2](notebooks/15_paper_table2.py): NMI, ARI, ACC trên dữ liệu tác giả cung cấp; ghi riêng mức tự nhiên và requested-k.
- [Notebook 16 — Figure 3](notebooks/16_paper_figure3.py): số cụm, purity và NMI theo cấp. STL-10 là đối chứng bổ sung, không thuộc các đường Figure 3 gốc.
- Nguồn: https://github.com/ssarfraz/FINCH-Clustering và bản fork lịch sử https://github.com/QinghaiZheng1992/FINCH-Clustering-OLD. Chỉ dùng dữ liệu MAT, không dùng mã FINCH của tác giả. Mice 1077×77, MNIST-10K 10000×4096, STL-10 13000×2048. Tự tải, kiểm tra kích thước/nhãn, ghi SHA-256 và revision. Nếu nguồn không có, báo lỗi; không dùng proxy thay thế.
- Chạy từ Group_9: `py -3.13 -m src.paper_reproduction`. Kết quả thực tế: `results/paper_reproduction/table2.csv`, `figure3.csv`, `figure3.png`, `errors.csv`. Chênh lệch là điểm phần trăm; không khẳng định khớp giao thức tuyệt đối chỉ dựa vào kích thước. Kết quả mới được tổng hợp trong báo cáo và mục bên dưới. Hai link Molab/W&B mới chưa được xuất bản.
- Notebook 04 tự tải dữ liệu UCI/MNIST raw; giữ kết quả cũ làm đối chứng, không đánh đồng với dữ liệu đặc trưng CNN.

### Nguồn dữ liệu đối chứng

# Data provenance: prevent incorrect scientific claims

| Input | Source | Use | Ground-truth label used to fit FINCH? |
|---|---|---|---|
| Wine | scikit-learn built-in Wine (178 samples) | Table 2 analogue; ablation | No |
| Digits | scikit-learn built-in load_digits (1797 samples, 8x8) | Table 2/4/5/6 analogue | No (except class count in named oracle variants) |
| Wisconsin Breast Cancer | scikit-learn built-in | New unseen dataset | No (except oracle variants) |
| Synthetic face proxies | make_blobs-like seeded independent Gaussian class centers (1200 / 1600) | Table 3 analogue | No (except oracle variants) |
| DIGITS resampled | load_digits samples drawn with replacement, perturbed with Gaussian noise | Table 4 scaling | No (except oracle variants) |
| Mice Protein | UCI 342 (optional download) | Paper Table 2 partial reproduction | No |
| MNIST 10k | Keras MNIST test pixels (optional download) | Paper Table 2 partial reproduction | No |
| Original FINCH paper | Sarfraz et al., CVPR 2019 | Equation / original reference numbers | Not applicable |

Primary concern: Original paper uses specified pretrained CNN image representations for several datasets. Raw image pixels or other image features produce a fundamentally different metric space. Do not claim results are "close" or "far" based on a proxy comparison or compute relative deviations to the paper in those cases.

### Tóm tắt kết quả bản trước

# Results summary (measured offline, not original FINCH feature reproduction)

### Main accuracy analogues

Table 2:

| dataset              | method                |   pred_k |   NMI |   ARI |   ACC |
|:---------------------|:----------------------|---------:|------:|------:|------:|
| wine_OFFLINE_PROXY   | FINCH_silhouette_auto |        3 | 0.709 | 0.726 | 0.904 |
| wine_OFFLINE_PROXY   | FINCH_oracle_true_k   |        3 | 0.709 | 0.726 | 0.904 |
| wine_OFFLINE_PROXY   | KMeans_oracle_true_k  |        3 | 0.876 | 0.897 | 0.966 |
| wine_OFFLINE_PROXY   | Ward_oracle_true_k    |        3 | 0.786 | 0.790 | 0.927 |
| digits_OFFLINE_PROXY | FINCH_silhouette_auto |       19 | 0.777 | 0.632 | 0.644 |
| digits_OFFLINE_PROXY | FINCH_oracle_true_k   |       10 | 0.579 | 0.208 | 0.436 |
| digits_OFFLINE_PROXY | KMeans_oracle_true_k  |       10 | 0.628 | 0.475 | 0.605 |
| digits_OFFLINE_PROXY | Ward_oracle_true_k    |       10 | 0.796 | 0.664 | 0.745 |

Table 3 (synthetic face proxy):

| dataset                | method                |   pred_k |   NMI |   ARI |   ACC |
|:-----------------------|:----------------------|---------:|------:|------:|------:|
| face_proxy_A_SYNTHETIC | FINCH_silhouette_auto |        5 | 1.000 | 1.000 | 1.000 |
| face_proxy_A_SYNTHETIC | FINCH_oracle_true_k   |        5 | 1.000 | 1.000 | 1.000 |
| face_proxy_A_SYNTHETIC | KMeans_oracle_true_k  |        5 | 1.000 | 1.000 | 1.000 |
| face_proxy_A_SYNTHETIC | Ward_oracle_true_k    |        5 | 1.000 | 1.000 | 1.000 |
| face_proxy_B_SYNTHETIC | FINCH_silhouette_auto |        3 | 0.745 | 0.635 | 0.716 |
| face_proxy_B_SYNTHETIC | FINCH_oracle_true_k   |        6 | 1.000 | 1.000 | 1.000 |
| face_proxy_B_SYNTHETIC | KMeans_oracle_true_k  |        6 | 1.000 | 1.000 | 1.000 |
| face_proxy_B_SYNTHETIC | Ward_oracle_true_k    |        6 | 1.000 | 1.000 | 1.000 |

Table 4 (resampled Digits, not MNIST 8M):

| dataset                      | method                |   pred_k |   NMI |   ARI |   ACC |
|:-----------------------------|:----------------------|---------:|------:|------:|------:|
| digits_resampled_n1200_PROXY | FINCH_silhouette_auto |       13 | 0.801 | 0.730 | 0.784 |
| digits_resampled_n1200_PROXY | FINCH_oracle_true_k   |       10 | 0.741 | 0.548 | 0.698 |
| digits_resampled_n1200_PROXY | KMeans_oracle_true_k  |       10 | 0.569 | 0.394 | 0.560 |
| digits_resampled_n1200_PROXY | Ward_oracle_true_k    |       10 | 0.647 | 0.480 | 0.597 |
| digits_resampled_n2400_PROXY | FINCH_silhouette_auto |      731 | 0.517 | 0.022 | 0.039 |
| digits_resampled_n2400_PROXY | FINCH_oracle_true_k   |       10 | 0.402 | 0.089 | 0.324 |
| digits_resampled_n2400_PROXY | KMeans_oracle_true_k  |       10 | 0.629 | 0.478 | 0.622 |
| digits_resampled_n2400_PROXY | Ward_oracle_true_k    |       10 | 0.709 | 0.566 | 0.660 |

Table 6 (MLP pseudo-label, not paper model):

| method                      |   pred_k |   NMI |   ARI |   ACC |
|:----------------------------|---------:|------:|------:|------:|
| FINCH_before_self_training  |       19 | 0.777 | 0.632 | 0.644 |
| FINCH_after_pseudolabel_MLP |        8 | 0.816 | 0.701 | 0.762 |

Multiseed noise ablation:

|   sigma |   mean_NMI |   sd_NMI |   mean_ARI |   mean_ACC |   mean_pred_k |   runs |
|--------:|-----------:|---------:|-----------:|-----------:|--------------:|-------:|
|   0.000 |      0.709 |    0.000 |      0.726 |      0.904 |         3.000 |  8.000 |
|   0.150 |      0.696 |    0.087 |      0.650 |      0.817 |         2.625 |  8.000 |
|   0.300 |      0.687 |    0.054 |      0.655 |      0.823 |         3.000 |  8.000 |
|   0.600 |      0.616 |    0.092 |      0.562 |      0.755 |         3.000 |  8.000 |

## Key interpretation

- FINCH auto can overfragment into hundreds of clusters as n grows; inspect predicted k alongside NMI and ACC.
- High synthetic face scores measure constructed center separation, not real face recognition.
- Pseudolabel MLP improves NMI for this single seed, but generality is unverified.
- Eight-seed noise experiments show variability (nonzero SD), not uniform monotonic deterioration per seed.
- No relative error from these proxies is scientifically meaningful against original paper tables.
- Times are machine- and implementation-specific; original papers metrics are preserved separately.

### Đối chiếu rubric bản trước

# Đối chiếu rubric với bằng chứng thực tế

Mục tiêu của nhóm là mức **Tốt và cố gắng hướng tới Xuất sắc**, không khẳng định trước điểm chấm.

| Tiêu chí của đề | Bằng chứng có thể kiểm tra | Điều còn thiếu |
|---|---|---|
| A. Bối cảnh, tiền nhiệm, đóng góp | `Report.pdf`: Giới thiệu, K-Means/HAC/Spectral | Giảng viên hỏi đáp sẽ đánh giá thực sự hiểu bài |
| A. Công thức và phương pháp | `src/finch.py`, test `test_implicit_edges_equal_literal_equation` | Tự giải thích Eq. 1 và cách chọn mức |
| A. Phê bình và giả định | Report: độ phức tạp kNN, tie, chọn mức, oracle k; `results/rigorous` | Tăng bài thực nghiệm thực địa nếu có |
| B. Cài đặt độc lập | `src/finch.py`, 15 test, đối chiếu 10 phân hoạch Mice với gói tham chiếu | Phân hoạch khớp không xác nhận giao thức dữ liệu giống paper |
| B. Thực nghiệm cốt lõi | `notebooks/04`, Mice thật; NMI tại 8 cụm so với Table 2 | Preprocessing paper chưa xác minh; NMI tương đối -47.79% chỉ là chênh lệch mô tả |
| B. Thí nghiệm bổ sung | `notebooks/05` đến `09` (proxy Tables 2--6) | Không trình bày như benchmark gốc |
| B. Phân tích sai lệch | `report/mice_validation_section.tex` + CSV và bảng reference | Nêu rõ khác biệt dữ liệu/tiền xử lý/chọn mức |
| B. Ablation có insight | `notebooks/11`, 20 seed/mức, NN change rate + ARI clean | Cần diễn giải suy luận nhân quả có điều kiện |
| B. Dữ liệu mới | `notebooks/03`, Wisconsin Breast Cancer | Có thể bổ sung domain khác sau này |
| B. Tính ổn định | `notebooks/12`, `13`, `14` | Tái chạy trên thiết bị nhóm, lưu log |
| Theo dõi và nộp bài | README, requirements, report PDF, paper PDF; marimo export 14/14 thành công | GitHub/Molab/W&B công khai cần tài khoản nhóm; xác nhận paper cần giảng viên |

## Điều không được tuyên bố

1. Không nói “FINCH tái hiện Table 3 trên người thật” khi chỉ chạy synthetic Gaussian.
2. Không nói “chạy MNIST 8,1 triệu” khi chỉ chạy Digits resampling.
3. Không nhập số liệu của tác giả vào cột kết quả tự chạy.
4. Không ghép % sai lệch của Wine/Digits với Mice/MNIST; chênh lệch Mice cũng chưa phải sai số cùng giao thức.
5. Phân biệt marimo export đã thực thi cell với việc xuất bản notebook lên Molab.

Những câu này giúp phần báo cáo và vấn đáp trung thực về phạm vi đã triển khai.

### Thông tin bài báo

# Bài báo khoa học được lựa chọn

M. Saquib Sarfraz, Vivek Sharma, and Rainer Stiefelhagen, **Efficient Parameter-Free Clustering Using First Neighbor Relations**, IEEE/CVF CVPR 2019, pp. 8934-8943.

- Official paper: https://openaccess.thecvf.com/content_CVPR_2019/html/Sarfraz_Efficient_Parameter-Free_Clustering_Using_First_Neighbor_Relations_CVPR_2019_paper.html
- Open-access PDF: https://arxiv.org/pdf/1902.11266
- Run `python -m scripts.download_paper` with Internet access to create **paper/paper.pdf**.

**Xác nhận của nhóm:** FINCH đã được giảng viên chấp thuận và không trùng đăng ký với nhóm khác. Phần `src/finch.py` do nhóm tự triển khai theo công thức và thuật toán trong bài.

### Liên kết tham khảo

FINCH (Sarfraz, Sharma, Stiefelhagen), CVPR 2019
IEEE Xplore: https://ieeexplore.ieee.org/document/8954136
DOI: https://doi.org/10.1109/CVPR.2019.00914
CVF page: https://openaccess.thecvf.com/content_CVPR_2019/html/Sarfraz_Efficient_Parameter-Free_Clustering_Using_First_Neighbor_Relations_CVPR_2019_paper.html
Official free PDF: https://openaccess.thecvf.com/content_CVPR_2019/papers/Sarfraz_Efficient_Parameter-Free_Clustering_Using_First_Neighbor_Relations_CVPR_2019_paper.pdf
Author reference repository (DO NOT COPY source): https://github.com/ssarfraz/FINCH-CLustering
Original project assignment: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/
marimo: https://marimo.io/
Molab: https://molab.marimo.io/
W&B: https://wandb.ai/

No UTM tracking parameters are included in these URLs.
Group confirmation: FINCH was approved by the instructor and was not already registered by another group.


### Giao thức đối chiếu Mice Protein (MATLAB lịch sử)

- Đối chiếu riêng Mice bằng FINCH có giới hạn khoảng cách: lấy khoảng cách lớn nhất trên toàn bộ cạnh Equation 1 của phân hoạch đầu tiên; ở cấp sau loại cạnh vượt giới hạn đó. Giới hạn không được điều chỉnh theo nhãn hoặc NMI.
- Nguồn mô tả giao thức: https://github.com/QinghaiZheng1992/FINCH-Clustering-OLD/tree/master/matlab. Mã Python tự cài đặt, không import FINCH của tác giả. MNIST-10K và STL-10 giữ giao thức cũ. Cột `protocol` trong Table 2 phân biệt hai giao thức.
- Kết quả mới phải lấy từ lần chạy thực tế; không mặc định rằng số cụm hoặc NMI khớp bài báo.

<!-- MLP300_BEGIN -->
### Cập nhật thực nghiệm MLP (tối đa 300 vòng)

- Một seed: NMI 0.777435 → 0.746122, ACC 0.644407 → 0.516973.
- Ba seed: NMI trung bình 0.777810 (SD 0.010693), ARI 0.634076, ACC 0.677054.
- Kết quả mới chưa đồng bộ lên W&B/Molab; các link cũ là phiên bản trước.
<!-- MLP300_END -->
